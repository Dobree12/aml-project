"""Dense (embedding) retrieval and hybrid fusion.

``DenseRetriever`` needs ``sentence-transformers`` (``pip install sentence-transformers``); it is an
optional upgrade over BM25. ``HybridRetriever`` fuses any retrievers with Reciprocal Rank Fusion,
which MedRAG found beneficial for medical retrieval (combining several retrievers).
"""
from __future__ import annotations

from typing import Callable, Sequence

from ..contracts import Evidence, Retriever

GENERAL_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
BIOMEDICAL_MODEL = "pritamdeka/S-PubMedBert-MS-MARCO"


class DenseRetriever:
    """Cosine similarity between normalised sentence embeddings. ``encode`` can be injected for tests."""

    name = "dense"

    def __init__(self, passages: list[Evidence], model_name: str = GENERAL_MODEL,
                 encode: Callable[[Sequence[str]], list[list[float]]] | None = None):
        if encode is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:
                raise RuntimeError("DenseRetriever needs sentence-transformers: "
                                   "pip install sentence-transformers") from e
            model = SentenceTransformer(model_name)
            encode = lambda texts: model.encode(list(texts), normalize_embeddings=True).tolist()  # noqa: E731
            self.name = f"dense:{model_name}"
        self.encode = encode
        self.passages = passages
        self.matrix = [_normalise(v) for v in encode([f"{p.title}. {p.text}" for p in passages])]

    def retrieve(self, query: str, k: int = 5) -> list[Evidence]:
        q = _normalise(self.encode([query])[0])
        sims = [(i, sum(a * b for a, b in zip(q, row))) for i, row in enumerate(self.matrix)]
        sims.sort(key=lambda x: -x[1])
        return [_with_score(self.passages[i], s) for i, s in sims[:k]]


class HybridRetriever:
    """Reciprocal Rank Fusion: score(d) = sum_r 1 / (rrf_k + rank_r(d))."""

    def __init__(self, retrievers: list[Retriever], rrf_k: int = 60, depth: int = 20):
        self.retrievers, self.rrf_k, self.depth = retrievers, rrf_k, depth
        self.name = "hybrid(" + "+".join(getattr(r, "name", type(r).__name__) for r in retrievers) + ")"

    def retrieve(self, query: str, k: int = 5) -> list[Evidence]:
        fused: dict[str, float] = {}
        by_id: dict[str, Evidence] = {}
        for r in self.retrievers:
            for rank, p in enumerate(r.retrieve(query, k=self.depth), 1):
                fused[p.id] = fused.get(p.id, 0.0) + 1.0 / (self.rrf_k + rank)
                by_id.setdefault(p.id, p)
        best = sorted(fused.items(), key=lambda x: -x[1])[:k]
        return [_with_score(by_id[i], s) for i, s in best]


def _normalise(v: Sequence[float]) -> list[float]:
    norm = sum(x * x for x in v) ** 0.5 or 1.0
    return [x / norm for x in v]


def _with_score(p: Evidence, score: float) -> Evidence:
    return Evidence(id=p.id, source=p.source, title=p.title, text=p.text, score=round(float(score), 4), url=p.url)
