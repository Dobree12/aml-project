"""Orchestrator: runs the agents for one case, keeps the trace, saves the run, records the review.

Control flow (code-driven, so it is predictable and auditable; the LLM decides only inside the
reasoning step, where it chooses its own evidence searches):

    Image Analysis -> Biomarker (conditional) -> Literature Retrieval -> Clinical Reasoning -> Report
                                                                              |  (fallback: rule-based)
    -> saved as DRAFT -> radiologist review: accepted / edited / rejected (appended to the audit log)

A failing agent does not stop the case: its error is logged and the next agents work with what is
available (e.g. without the imaging model the report still gives the size-based guideline advice).
"""
from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import __version__
from .agents import (BiomarkerAgent, CaseState, ClinicalReasoningAgent, ImageAnalysisAgent, LiteratureAgent,
                     ReportAgent)
from .contracts import CaseInput, MalignancyModel, Reasoner, Retriever, VirtualBiopsyModel, to_dict
from .model_cards import ModelCards
from .report import render_markdown

APP_DIR = Path(__file__).resolve().parent.parent
RUNS_DIR = APP_DIR / "runs"
REVIEW_DECISIONS = ("accepted", "edited", "rejected")


class Orchestrator:
    def __init__(self, malignancy_model: MalignancyModel, biopsy_model: VirtualBiopsyModel, retriever: Retriever,
                 reasoner: Reasoner, cards: ModelCards | None = None, demo_mode: bool = False,
                 runs_dir: str | Path = RUNS_DIR):
        self.cards = cards or ModelCards.load()
        self.retriever, self.reasoner, self.demo_mode = retriever, reasoner, demo_mode
        self.runs_dir = Path(runs_dir)
        self.image_agent = ImageAnalysisAgent(malignancy_model, self.cards, demo_mode=demo_mode)
        self.biomarker_agent = BiomarkerAgent(biopsy_model, self.cards)
        self.literature_agent = LiteratureAgent(retriever)
        self.reasoning_agent = ClinicalReasoningAgent(reasoner, retriever)
        self.report_agent = ReportAgent()
        self.malignancy_model, self.biopsy_model = malignancy_model, biopsy_model

    def provenance(self, run_id: str) -> dict[str, Any]:
        return {
            "system_version": __version__, "run_id": run_id, "demo_mode": self.demo_mode,
            "malignancy_model": getattr(self.malignancy_model, "name", "?"),
            "biopsy_model": getattr(self.biopsy_model, "name", "?"),
            "retriever": getattr(self.retriever, "name", type(self.retriever).__name__),
            "corpus_size": len(getattr(self.retriever, "passages", [])),
            "reasoner": self.reasoner.name,
            "model_cards": {k: {"model": v.model, "source": v.source} for k, v in self.cards.heads.items()},
        }

    def run(self, case: CaseInput, clinical: dict[str, Any] | None = None) -> CaseState:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
        state = CaseState(case=case, clinical=dict(clinical or {}))
        state.log("orchestrator", "start", run_id=run_id, case_id=case.case_id, clinical=state.clinical,
                  input_sha256=_input_hash(case))

        for agent in (self.image_agent, self.biomarker_agent, self.literature_agent, self.reasoning_agent):
            try:
                agent.run(state)
            except Exception as exc:
                state.errors.append(f"{agent.name}: {exc}")
                state.log(agent.name, "error", error=str(exc))
                if agent is self.image_agent:   # continue without the imaging model
                    state.findings.setdefault("malignancy", {"usable": False, "reliability": f"model error: {exc}",
                                                             "model": getattr(self.malignancy_model, "name", "?")})
                    state.findings.setdefault("nodule", {
                        "diameter_mm": state.clinical.get("diameter_mm"), "size_source": state.clinical.get("size_source"),
                        "type": state.clinical.get("type", "solid"),
                        "context": state.clinical.get("context", "incidental"),
                        "patient_risk": state.clinical.get("patient_risk", "unknown")})
        self.report_agent.run(state, self.provenance(run_id))
        state.status = "draft"
        state.log("orchestrator", "done", status=state.status, errors=len(state.errors))
        return state

    def save(self, state: CaseState) -> Path:
        assert state.report is not None
        run_dir = self.runs_dir / state.case.case_id / state.report["provenance"]["run_id"]
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "report.json").write_text(json.dumps(state.report, indent=2, default=str), encoding="utf-8")
        (run_dir / "report.md").write_text(render_markdown(state.report), encoding="utf-8")
        with open(run_dir / "trace.jsonl", "w", encoding="utf-8") as f:
            for event in state.trace:
                f.write(json.dumps(event, default=str) + "\n")
        (run_dir / "case.json").write_text(json.dumps(to_dict(state.case), indent=2), encoding="utf-8")
        return run_dir


def review(run_dir: str | Path, decision: str, reviewer: str, comment: str = "",
           edited_recommendations: list[str] | None = None) -> dict[str, Any]:
    """Record the radiologist's decision. The original draft is never overwritten: the review is
    appended to the trace and stored next to the draft, so the record shows both."""
    if decision not in REVIEW_DECISIONS:
        raise ValueError(f"decision must be one of {REVIEW_DECISIONS}")
    if decision == "edited" and not edited_recommendations:
        raise ValueError("an 'edited' review needs the edited recommendations")
    if decision == "rejected" and not comment:
        raise ValueError("a rejection needs a comment (reason), so the case can be audited")
    run_dir = Path(run_dir)
    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    entry = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "agent": "radiologist",
             "event": "review", "decision": decision, "reviewer": reviewer, "comment": comment,
             "edited_recommendations": edited_recommendations or [],
             "draft_sha256": hashlib.sha256((run_dir / "report.json").read_bytes()).hexdigest()}
    reviews_path = run_dir / "reviews.json"
    reviews = json.loads(reviews_path.read_text(encoding="utf-8")) if reviews_path.exists() else []
    reviews.append(entry)
    reviews_path.write_text(json.dumps(reviews, indent=2), encoding="utf-8")
    with open(run_dir / "trace.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    return {"case_id": report["case_id"], "final_status": decision, "reviews": len(reviews)}


def _input_hash(case: CaseInput) -> str | None:
    if case.patch_path and Path(case.patch_path).exists():
        return hashlib.sha256(Path(case.patch_path).read_bytes()).hexdigest()
    return None
