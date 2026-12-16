"""LLM clinical reasoner: Claude with an evidence-search tool, in a manual agentic loop.

The loop is written by hand (not the SDK tool runner) so that every tool call is recorded in the
case trace, the number of searches is capped, and the final answer is validated against the
evidence before it reaches the report. The answer is constrained to a JSON schema (structured
outputs), and every recommendation must cite passage ids the model has actually seen.
"""
from __future__ import annotations

import json
from typing import Any

from ..contracts import RISK_BANDS, ClinicalAssessment, Evidence, Recommendation, Retriever
from ..llm import DEFAULT_EFFORT, DEFAULT_MODEL, create_message, final_text, make_client

SYSTEM_PROMPT = """\
You are the clinical reasoning agent of Mosaic of Evidence, a research decision-support system for \
pulmonary nodules on chest CT. You draft the assessment section of a report that a radiologist will \
review, edit or reject. You never make the final decision.

You receive the findings of the imaging agents as JSON, including, for each model head, whether it is \
validated well enough to be used ("usable") and why. You also receive evidence passages from clinical \
guidelines and the literature, each with an id in square brackets.

Rules:
- Base every recommendation on the evidence passages. Cite the passage ids that support it in \
"citations", copying the ids exactly. A recommendation without a supporting passage must not be made; \
mention the gap in "caveats" instead.
- Use the search_evidence tool when the passages you have do not cover a point you need to make. \
Search with specific clinical terms. At most a few searches are needed.
- Respect the reliability flags. Do not report a probability from a head with usable = false; say \
that the system abstains for that head and what should be done instead (for example tissue testing).
- Choose the size- and context-specific guideline (Fleischner for incidental nodules, Lung-RADS for \
screening). If the nodule size or the context is missing, say so rather than assuming it.
- State the uncertainty: ask for a second read when the probability is close to the threshold, the \
uncertainty is high, or the risk band is intermediate or indeterminate.
- Keep recommendations short (one or two sentences each) and in plain clinical English.
- risk_band must be "indeterminate" when the malignancy head is not usable."""

SEARCH_TOOL = {
    "name": "search_evidence",
    "description": ("Search the knowledge base of clinical guidelines (Fleischner 2017, Lung-RADS v2022, "
                    "molecular testing guidelines) and literature. Returns passages with their ids, which "
                    "you can cite. Use specific clinical terms, e.g. 'Fleischner solid nodule 6 to 8 mm'."),
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "search query"},
            "k": {"type": "integer", "description": "number of passages to return, 1 to 8"},
        },
        "required": ["query", "k"],
        "additionalProperties": False,
    },
}

ASSESSMENT_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "risk_band": {"type": "string", "enum": list(RISK_BANDS) + ["indeterminate"]},
        "recommendations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"text": {"type": "string"},
                               "citations": {"type": "array", "items": {"type": "string"}}},
                "required": ["text", "citations"],
                "additionalProperties": False,
            },
        },
        "caveats": {"type": "array", "items": {"type": "string"}},
        "needs_second_read": {"type": "boolean"},
    },
    "required": ["summary", "risk_band", "recommendations", "caveats", "needs_second_read"],
    "additionalProperties": False,
}


def format_passages(passages: list[Evidence]) -> str:
    return "\n\n".join(f"[{p.id}] {p.title}\n{p.text}" for p in passages) or "(no passages)"


def for_llm(findings: dict[str, Any]) -> dict[str, Any]:
    """Data minimisation: the model receives the derived findings only, without file paths (which contain the
    case identifier). No image and no identifier leaves the machine."""
    def strip(x):
        if isinstance(x, dict):
            return {k: strip(v) for k, v in x.items() if k not in ("saliency_path", "patch_path", "case_id")}
        if isinstance(x, list):
            return [strip(v) for v in x]
        return x
    return strip(findings)


class ClaudeReasoner:
    def __init__(self, client=None, model: str = DEFAULT_MODEL, effort: str = DEFAULT_EFFORT,
                 max_searches: int = 4, max_tokens: int = 16000):
        self.client = client or make_client()
        self.model, self.effort = model, effort
        self.max_searches, self.max_tokens = max_searches, max_tokens
        self.name = f"claude:{model}"
        self.tool_log: list[dict[str, Any]] = []      # read by the orchestrator for the trace
        self.usage: list[dict[str, int]] = []

    def assess(self, findings: dict[str, Any], retriever: Retriever,
               evidence: list[Evidence]) -> tuple[ClinicalAssessment, list[Evidence]]:
        self.tool_log, self.usage = [], []
        seen = {e.id: e for e in evidence}
        messages: list[dict[str, Any]] = [{"role": "user", "content": (
            "Findings of the imaging agents:\n```json\n" + json.dumps(for_llm(findings), indent=2) + "\n```\n\n"
            "Evidence retrieved so far:\n" + format_passages(evidence) + "\n\n"
            "Draft the assessment.")}]
        searches = 0

        for _ in range(self.max_searches + 2):
            response = create_message(
                self.client, model=self.model, max_tokens=self.max_tokens, system=SYSTEM_PROMPT,
                tools=[SEARCH_TOOL], messages=messages,
                output_config={"effort": self.effort,
                               "format": {"type": "json_schema", "schema": ASSESSMENT_SCHEMA}})
            self._record_usage(response)
            if response.stop_reason != "tool_use":
                break
            messages.append({"role": "assistant", "content": response.content})
            results = []
            for block in response.content:
                if getattr(block, "type", "") != "tool_use":
                    continue
                if block.name != SEARCH_TOOL["name"]:
                    results.append({"type": "tool_result", "tool_use_id": block.id, "is_error": True,
                                    "content": f"Unknown tool {block.name}."})
                    continue
                searches += 1
                if searches > self.max_searches:
                    results.append({"type": "tool_result", "tool_use_id": block.id, "is_error": True,
                                    "content": "Search limit reached. Write the assessment with the evidence "
                                               "you already have."})
                    continue
                query = str(block.input.get("query", ""))
                k = min(max(int(block.input.get("k", 5)), 1), 8)
                found = retriever.retrieve(query, k=k)
                for e in found:
                    seen.setdefault(e.id, e)
                self.tool_log.append({"tool": "search_evidence", "query": query, "k": k,
                                      "returned": [e.id for e in found]})
                results.append({"type": "tool_result", "tool_use_id": block.id,
                                "content": format_passages(found)})
            messages.append({"role": "user", "content": results})
        else:
            raise RuntimeError("reasoner did not finish within the tool-call budget")

        if response.stop_reason == "max_tokens":
            raise RuntimeError("reasoner output truncated (max_tokens)")
        data = json.loads(final_text(response))
        return self._to_assessment(data), list(seen.values())

    def _to_assessment(self, data: dict[str, Any]) -> ClinicalAssessment:
        return ClinicalAssessment(
            summary=data["summary"], risk_band=data["risk_band"],
            recommendations=[Recommendation(r["text"], list(r["citations"])) for r in data["recommendations"]],
            caveats=list(data["caveats"]), needs_second_read=bool(data["needs_second_read"]), reasoner=self.name)

    def _record_usage(self, response) -> None:
        u = getattr(response, "usage", None)
        if u is not None:
            self.usage.append({"input_tokens": getattr(u, "input_tokens", 0) or 0,
                               "output_tokens": getattr(u, "output_tokens", 0) or 0})
