"""Evaluation of the retrieval component and of the citations in generated reports.

Retrieval: Recall@k, MRR and nDCG@k over a labelled query set (``knowledge/eval_queries.jsonl``).
Citations: (1) validity - every cited id must be among the passages the reasoner was given;
(2) support - whether the cited passages back the recommendation, with a lexical proxy that needs
no model, or with an LLM judge (``ClaudeSupportJudge``, costs API calls).

Usage:  python -m mosaic.rag.evaluate [--k 1 3 5] [--dense] [--out results.json]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from ..contracts import ClinicalAssessment, Evidence, Retriever
from .bm25 import tokenize
from .corpus import KNOWLEDGE_DIR, load_corpus

EVAL_QUERIES = KNOWLEDGE_DIR / "eval_queries.jsonl"


def load_queries(path: str | Path = EVAL_QUERIES) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def retrieval_metrics(retriever: Retriever, queries: list[dict[str, Any]],
                      ks: tuple[int, ...] = (1, 3, 5)) -> dict[str, float]:
    depth = max(ks)
    recall = {k: 0.0 for k in ks}
    ndcg = {k: 0.0 for k in ks}
    mrr = 0.0
    for q in queries:
        relevant = set(q["relevant"])
        ranked = [p.id for p in retriever.retrieve(q["query"], k=depth)]
        for k in ks:
            hits = relevant & set(ranked[:k])
            recall[k] += len(hits) / len(relevant)
            dcg = sum(1 / math.log2(i + 2) for i, pid in enumerate(ranked[:k]) if pid in relevant)
            idcg = sum(1 / math.log2(i + 2) for i in range(min(k, len(relevant))))
            ndcg[k] += dcg / idcg
        first = next((i for i, pid in enumerate(ranked) if pid in relevant), None)
        mrr += 0.0 if first is None else 1 / (first + 1)
    n = len(queries)
    out = {f"Recall@{k}": recall[k] / n for k in ks}
    out.update({f"nDCG@{k}": ndcg[k] / n for k in ks})
    out[f"MRR@{depth}"] = mrr / n
    out["n_queries"] = n
    return out


def citation_validity(assessment: ClinicalAssessment, allowed: list[Evidence]) -> dict[str, float]:
    """Share of recommendations with at least one citation, and of citations that point to a passage
    the reasoner actually saw (an invalid id means a fabricated reference)."""
    allowed_ids = {e.id for e in allowed}
    recs = assessment.recommendations
    cites = [c for r in recs for c in r.citations]
    return {
        "recommendations": len(recs),
        "cited_recommendations": sum(1 for r in recs if r.citations) / len(recs) if recs else 1.0,
        "valid_citations": sum(1 for c in cites if c in allowed_ids) / len(cites) if cites else 1.0,
    }


def lexical_support(claim: str, passages: list[Evidence], threshold: float = 0.5) -> tuple[bool, float]:
    """Proxy for 'the cited passages support the claim': share of the claim's content words and
    numbers that occur in the cited passages. Cheap and deterministic, but it rewards copying and
    misses paraphrases, so report it as a proxy and confirm with the LLM judge or a manual check."""
    claim_terms = set(tokenize(claim))
    if not claim_terms or not passages:
        return False, 0.0
    passage_terms = set(t for p in passages for t in tokenize(f"{p.title} {p.text}"))
    overlap = len(claim_terms & passage_terms) / len(claim_terms)
    return overlap >= threshold, round(overlap, 3)


def report_support(assessment: ClinicalAssessment, allowed: list[Evidence]) -> dict[str, Any]:
    by_id = {e.id: e for e in allowed}
    rows = []
    for r in assessment.recommendations:
        cited = [by_id[c] for c in r.citations if c in by_id]
        ok, score = lexical_support(r.text, cited)
        rows.append({"recommendation": r.text, "citations": r.citations, "supported": ok, "overlap": score})
    supported = sum(1 for row in rows if row["supported"])
    return {"supported_share": supported / len(rows) if rows else 1.0, "details": rows}


class ClaudeSupportJudge:
    """LLM judge: does the cited evidence support the recommendation? Each call is billed."""

    SCHEMA = {
        "type": "object",
        "properties": {
            "verdict": {"type": "string", "enum": ["supported", "partially_supported", "not_supported"]},
            "explanation": {"type": "string"},
        },
        "required": ["verdict", "explanation"],
        "additionalProperties": False,
    }

    def __init__(self, client=None, model: str | None = None):
        from ..llm import DEFAULT_MODEL, make_client
        self.client = client or make_client()
        self.model = model or DEFAULT_MODEL

    def judge(self, claim: str, passages: list[Evidence]) -> dict[str, str]:
        from ..llm import create_message, final_text
        evidence = "\n\n".join(f"[{p.id}] {p.title}\n{p.text}" for p in passages) or "(no evidence cited)"
        response = create_message(
            self.client, model=self.model, max_tokens=2000,
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": self.SCHEMA}},
            system=("You check citations in draft radiology reports. Decide only from the quoted evidence "
                    "whether it supports the recommendation. Do not use outside knowledge."),
            messages=[{"role": "user", "content": f"Recommendation:\n{claim}\n\nCited evidence:\n{evidence}"}],
        )
        return json.loads(final_text(response))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate the retrievers on the labelled query set.")
    parser.add_argument("--k", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--dense", action="store_true", help="also evaluate dense and hybrid retrieval "
                                                             "(needs sentence-transformers)")
    parser.add_argument("--model", default=None, help="sentence-transformers model for --dense")
    parser.add_argument("--out", default=None, help="write the metrics to this JSON file")
    args = parser.parse_args(argv)

    from .bm25 import BM25Retriever
    corpus = load_corpus()
    queries = load_queries()
    retrievers: dict[str, Retriever] = {"BM25": BM25Retriever(corpus)}
    if args.dense:
        from .dense import GENERAL_MODEL, DenseRetriever, HybridRetriever
        dense = DenseRetriever(corpus, model_name=args.model or GENERAL_MODEL)
        retrievers["Dense"] = dense
        retrievers["Hybrid (RRF)"] = HybridRetriever([retrievers["BM25"], dense])

    results = {name: retrieval_metrics(r, queries, tuple(args.k)) for name, r in retrievers.items()}
    print(f"Corpus: {len(corpus)} passages, {len(queries)} labelled queries")
    cols = [c for c in next(iter(results.values())) if c != "n_queries"]
    print(f"{'Retriever':<14}" + "".join(f"{c:>10}" for c in cols))
    for name, m in results.items():
        print(f"{name:<14}" + "".join(f"{m[c]:>10.3f}" for c in cols))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"corpus_size": len(corpus), "results": results}, indent=2))
        print("Saved", args.out)


if __name__ == "__main__":
    main()
