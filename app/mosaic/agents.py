"""The five agents of Mosaic of Evidence.

Each agent reads the shared ``CaseState``, does one job with the tools it is given, writes its
output back, and logs what it did in the case trace. Agents only see the tools they need:

=====================  ======================================  =====================================
agent                  tools                                   may decide
=====================  ======================================  =====================================
ImageAnalysisAgent     malignancy model, model cards           whether the malignancy head is usable
BiomarkerAgent         virtual-biopsy model, model cards       whether to run, which heads to abstain
LiteratureAgent        retriever                               which queries to run
ClinicalReasoningAgent reasoner (+ retriever through it)       recommendations, with citations
ReportAgent            -                                       which statements survive the
                                                               citation check
=====================  ======================================  =====================================
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from .contracts import (CaseInput, ClinicalAssessment, Evidence, MalignancyModel, Reasoner, Retriever,
                        VirtualBiopsyModel, to_dict)
from .model_cards import ModelCards
from .reasoning.rule_based import LOW, RuleBasedReasoner, guideline_rule


@dataclass
class CaseState:
    case: CaseInput
    clinical: dict[str, Any] = field(default_factory=dict)   # given by the radiologist: size, context, risk
    findings: dict[str, Any] = field(default_factory=dict)
    evidence: list[Evidence] = field(default_factory=list)
    allowed_evidence: list[Evidence] = field(default_factory=list)
    assessment: ClinicalAssessment | None = None
    report: dict[str, Any] | None = None
    trace: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    status: str = "created"

    def log(self, agent: str, event: str, **detail: Any) -> None:
        self.trace.append({"time": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                           "agent": agent, "event": event, **to_dict(detail)})


def nodule_type_from_texture(texture: float | None) -> str:
    """LIDC texture rating: 1 = non-solid (ground-glass), 3 = part-solid, 5 = solid."""
    if texture is None:
        return "solid"
    return "ground-glass" if texture < 2 else "part-solid" if texture < 4 else "solid"


def _model_matches(card_model: str, model_name: str) -> bool:
    return card_model == model_name.removeprefix("precomputed:")


class ImageAnalysisAgent:
    name = "image_analysis"

    def __init__(self, model: MalignancyModel, cards: ModelCards, demo_mode: bool = False):
        self.model, self.cards, self.demo_mode = model, cards, demo_mode

    def run(self, state: CaseState) -> None:
        t0 = time.perf_counter()
        pred = self.model.predict(state.case)
        card = self.cards.get("malignancy")
        if _model_matches(card.model, pred.model_name):
            usable, reason = card.reliability()
        elif self.demo_mode:
            usable, reason = True, "DEMO MODE: unvalidated model, output shown for illustration only"
        else:
            usable, reason = False, f"no validation results for model '{pred.model_name}'"
        attributes = {k: round(v, 2) for k, v in pred.attributes.items()}
        nodule = {
            "diameter_mm": state.clinical.get("diameter_mm"),
            "size_source": state.clinical.get("size_source"),
            "type": state.clinical.get("type") or nodule_type_from_texture(attributes.get("texture")),
            "context": state.clinical.get("context", "incidental"),
            "patient_risk": state.clinical.get("patient_risk", "unknown"),
        }
        state.findings["malignancy"] = {
            "probability": round(pred.probability, 4), "threshold": round(pred.threshold, 4),
            "uncertainty": round(pred.uncertainty, 4), "predicted_malignant": pred.predicted_malignant,
            "usable": usable, "reliability": reason, "model": pred.model_name,
            "saliency_path": pred.saliency_path,
        }
        state.findings["attributes"] = attributes
        state.findings["nodule"] = nodule
        state.log(self.name, "prediction", model=pred.model_name, probability=pred.probability,
                  uncertainty=pred.uncertainty, usable=usable, reason=reason,
                  ms=round(1000 * (time.perf_counter() - t0), 1))


class BiomarkerAgent:
    name = "biomarker"
    HEADS = ("subtype", "EGFR", "KRAS", "ALK")

    def __init__(self, model: VirtualBiopsyModel, cards: ModelCards, min_probability: float = LOW):
        self.model, self.cards, self.min_probability = model, cards, min_probability

    def run(self, state: CaseState) -> None:
        mal = state.findings.get("malignancy", {})
        if mal.get("usable") and mal["probability"] < self.min_probability:
            reason = (f"malignancy probability {mal['probability']:.2f} below {self.min_probability}; "
                      "subtype and biomarkers are only relevant for suspicious nodules")
            state.findings["virtual_biopsy"] = {"status": "skipped", "reason": reason}
            state.log(self.name, "skipped", reason=reason)
            return
        pred = self.model.predict(state.case)
        heads = {}
        for head in self.HEADS:
            card = self.cards.get(head)
            if _model_matches(card.model, pred.model_name):
                usable, reason = card.reliability()
            else:
                usable, reason = False, f"{head}: no validation results for model '{pred.model_name}'"
            value: Any = pred.subtype_probs if head == "subtype" else pred.biomarker_probs.get(head)
            heads[head] = {"usable": usable, "reason": reason,
                           # the value of an unusable head is withheld from the reasoner and the report
                           "value": value if usable else None}
        state.findings["virtual_biopsy"] = {"status": "run", "model": pred.model_name, "heads": heads}
        state.log(self.name, "prediction", model=pred.model_name,
                  usable=[h for h, v in heads.items() if v["usable"]],
                  abstained={h: v["reason"] for h, v in heads.items() if not v["usable"]})


class LiteratureAgent:
    name = "literature_retrieval"

    def __init__(self, retriever: Retriever, k: int = 3):
        self.retriever, self.k = retriever, k

    def queries(self, findings: dict[str, Any]) -> list[str]:
        nodule = findings.get("nodule", {})
        _, guideline_query, _ = guideline_rule(nodule)
        qs = [guideline_query]
        mal = findings.get("malignancy", {})
        if mal.get("usable") and mal["probability"] >= LOW:
            qs.append("nodule features associated with malignancy spiculation upper lobe risk factors")
        if findings.get("virtual_biopsy", {}).get("status") == "run":
            qs.append("molecular testing EGFR ALK tissue imaging cannot replace targeted therapy selection")
        if mal.get("saliency_path"):
            qs.append("Grad-CAM saliency map limitations explanation")
        return qs

    def run(self, state: CaseState) -> None:
        seen: dict[str, Evidence] = {}
        for q in self.queries(state.findings):
            hits = self.retriever.retrieve(q, k=self.k)
            for e in hits:
                seen.setdefault(e.id, e)
            state.log(self.name, "search", query=q, returned=[e.id for e in hits])
        state.evidence = list(seen.values())


class ClinicalReasoningAgent:
    name = "clinical_reasoning"

    def __init__(self, reasoner: Reasoner, retriever: Retriever, fallback: Reasoner | None = None):
        self.reasoner, self.retriever = reasoner, retriever
        self.fallback = fallback or RuleBasedReasoner()

    def run(self, state: CaseState) -> None:
        t0 = time.perf_counter()
        try:
            assessment, allowed = self.reasoner.assess(state.findings, self.retriever, state.evidence)
            used = self.reasoner.name
        except Exception as exc:  # LLM unavailable, refusal, malformed output, ...
            state.errors.append(f"{self.reasoner.name} failed: {exc}")
            state.log(self.name, "reasoner_failed", reasoner=self.reasoner.name, error=str(exc),
                      fallback=self.fallback.name)
            assessment, allowed = self.fallback.assess(state.findings, self.retriever, state.evidence)
            used = self.fallback.name
        for call in getattr(self.reasoner, "tool_log", []):
            state.log(self.name, "tool_call", **call)
        state.assessment, state.allowed_evidence = assessment, allowed
        state.log(self.name, "assessment", reasoner=used, risk_band=assessment.risk_band,
                  recommendations=len(assessment.recommendations),
                  usage=getattr(self.reasoner, "usage", None), ms=round(1000 * (time.perf_counter() - t0), 1))


class ReportAgent:
    """Applies the citation guard and assembles the draft report (see ``mosaic.report``)."""

    name = "report"

    def run(self, state: CaseState, provenance: dict[str, Any]) -> None:
        from .report import build_report
        state.report = build_report(state, provenance)
        q = state.report["quality"]
        state.log(self.name, "report", removed=len(state.report["removed_recommendations"]),
                  valid_citations=q["valid_citations"], supported_share=q["lexical_support"])
