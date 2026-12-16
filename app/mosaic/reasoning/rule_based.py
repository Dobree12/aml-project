"""Deterministic clinical reasoner: guideline tables + the reliability policy, no language model.

It is the offline baseline (and the fallback when the LLM reasoner fails). Every recommendation cites
the guideline passage it comes from; the passage must be returned by the retriever, otherwise the
recommendation is dropped and a caveat is added (so it never cites something it did not retrieve).
"""
from __future__ import annotations

from typing import Any

from ..contracts import ClinicalAssessment, Evidence, Recommendation, Retriever

LOW, HIGH = 0.25, 0.60           # risk bands on the malignancy probability
UNCERTAIN_STD = 0.15             # above this, a second read is requested
MARGIN = 0.10                    # |p - threshold| below this, a second read is requested


def risk_band(mal: dict[str, Any]) -> str:
    if not mal.get("usable"):
        return "indeterminate"
    p = mal["probability"]
    return "low" if p < LOW else "high" if p >= HIGH else "intermediate"


def guideline_rule(nodule: dict[str, Any]) -> tuple[str, str, str]:
    """(expected passage id, retrieval query, recommendation text) from size, type and context."""
    size, kind = nodule.get("diameter_mm"), nodule.get("type", "solid")
    context, risk = nodule.get("context", "incidental"), nodule.get("patient_risk", "unknown")
    if size is None:
        return ("macmahon2017fleischner#scope", "nodule size measurement average long short axis management",
                "Measure the nodule (mean of the long and short axes) and apply the size-based recommendations; "
                "the system was not given the nodule size.")
    if context == "screening":
        if kind != "solid":
            return ("acr2022lungrads#scope", "Lung-RADS screening subsolid nodule category",
                    "Classify this subsolid screening nodule with the Lung-RADS subsolid criteria.")
        if size < 6:
            return ("acr2022lungrads#cat2", "Lung-RADS category 2 benign annual screening",
                    f"Solid screening nodule of {size:g} mm: Lung-RADS 2, continue annual low-dose CT screening.")
        if size < 8:
            return ("acr2022lungrads#cat3", "Lung-RADS category 3 probably benign 6 month",
                    f"Solid screening nodule of {size:g} mm: Lung-RADS 3, low-dose CT in 6 months.")
        if size < 15:
            return ("acr2022lungrads#cat4a", "Lung-RADS category 4A suspicious 3 month PET/CT",
                    f"Solid screening nodule of {size:g} mm: Lung-RADS 4A, low-dose CT in 3 months; "
                    "PET/CT may be considered for a solid component of 8 mm or more.")
        return ("acr2022lungrads#cat4b", "Lung-RADS category 4B very suspicious tissue sampling",
                f"Solid screening nodule of {size:g} mm: Lung-RADS 4B, diagnostic chest CT, PET/CT and/or "
                "tissue sampling.")
    if kind != "solid":
        return ("macmahon2017fleischner#subsolid", "Fleischner subsolid ground-glass part-solid nodule follow-up",
                f"Subsolid ({kind}) incidental nodule of {size:g} mm: follow the Fleischner subsolid schedule "
                "(confirm persistence on follow-up CT before further work-up).")
    if size < 6:
        return ("macmahon2017fleischner#solid-lt6", "Fleischner single solid nodule smaller than 6 mm",
                f"Solid incidental nodule of {size:g} mm: no routine follow-up in a low-risk patient; optional "
                f"CT at 12 months if high risk (patient risk: {risk}).")
    if size <= 8:
        return ("macmahon2017fleischner#solid-6-8", "Fleischner single solid nodule 6 to 8 mm follow-up",
                f"Solid incidental nodule of {size:g} mm: CT at 6-12 months, then CT at 18-24 months "
                f"(considered if low risk, recommended if high risk; patient risk: {risk}).")
    return ("macmahon2017fleischner#solid-gt8", "Fleischner single solid nodule larger than 8 mm PET/CT tissue",
            f"Solid incidental nodule of {size:g} mm: consider CT at 3 months, PET/CT or tissue sampling.")


class RuleBasedReasoner:
    name = "rule-based"

    def assess(self, findings: dict[str, Any], retriever: Retriever,
               evidence: list[Evidence]) -> tuple[ClinicalAssessment, list[Evidence]]:
        pool = {e.id: e for e in evidence}
        caveats: list[str] = []

        def cite(expected: str, query: str) -> list[str]:
            if expected not in pool:
                for e in retriever.retrieve(query, k=5):
                    pool.setdefault(e.id, e)
            return [expected] if expected in pool else []

        recs: list[Recommendation] = []
        mal = findings.get("malignancy", {})
        band = risk_band(mal)

        # 1. guideline management from size / type / context
        expected, query, text = guideline_rule(findings.get("nodule", {}))
        ids = cite(expected, query)
        if ids:
            recs.append(Recommendation(text, ids))
        else:
            caveats.append(f"The guideline passage for this case ({expected}) was not found in the knowledge "
                           "base; management must be decided from the guideline directly.")

        # 2. imaging model output
        if mal.get("usable"):
            p, unc = mal["probability"], mal.get("uncertainty", 0.0)
            spiculated = findings.get("attributes", {}).get("spiculation", 1.0) >= 3.5
            if band == "high" and findings.get("nodule", {}).get("context") == "screening" and spiculated:
                ids = cite("acr2022lungrads#cat4b", "Lung-RADS 4X spiculation additional features")
                if ids:
                    recs.append(Recommendation("The model score is high and the nodule is spiculated; consider "
                                               "upgrading the screening category (4X).", ids))
            if band == "high":
                ids = cite("macmahon2017fleischner#risk-factors", "nodule features malignancy spiculation risk")
                if ids:
                    recs.append(Recommendation(
                        f"The imaging model rates the nodule as high risk (p = {p:.2f}); the radiologist "
                        "should weigh this together with the clinical risk factors and nodule morphology.", ids))
            if unc > UNCERTAIN_STD or abs(p - mal["threshold"]) < MARGIN:
                caveats.append(f"Model output close to the decision threshold or uncertain (p = {p:.2f}, "
                               f"threshold {mal['threshold']:.2f}, spread {unc:.2f}): a second read is advised.")
        else:
            caveats.append("The malignancy model is not validated well enough to be used "
                           f"({mal.get('reliability', 'no estimate')}); no risk estimate is given.")

        # 3. virtual biopsy
        vb = findings.get("virtual_biopsy")
        if vb and vb.get("status") == "run":
            abstained = [h for h, v in vb.get("heads", {}).items() if not v["usable"]]
            if abstained:
                ids = cite("lindeman2018molecular#not-imaging", "imaging replace molecular testing targeted therapy")
                ids += cite("lindeman2018molecular#testing", "EGFR ALK ROS1 testing advanced adenocarcinoma")
                if ids:
                    recs.append(Recommendation(
                        "The virtual biopsy cannot be relied on for " + ", ".join(abstained) + "; if malignancy is "
                        "confirmed, histology and molecular testing must be done on tissue, cytology or plasma.", ids))
        elif vb and vb.get("status") == "skipped":
            caveats.append(f"Virtual biopsy not run: {vb.get('reason')}.")

        # 4. explanation and oversight
        if mal.get("saliency_path"):
            ids = cite("selvaraju2017gradcam#limits", "Grad-CAM saliency map limitations")
            if ids:
                recs.append(Recommendation("Inspect the saliency map as supporting information only; it shows "
                                           "where the network looked, not why.", ids))
        caveats.append("Model labels in LIDC-IDRI are radiologists' opinions, not pathology; the scores are "
                       "decision support, not a diagnosis.")

        second_read = band in ("intermediate", "indeterminate") or any("second read" in c for c in caveats)
        summary = self._summary(findings, band)
        assessment = ClinicalAssessment(summary=summary, risk_band=band, recommendations=recs, caveats=caveats,
                                        needs_second_read=second_read, reasoner=self.name)
        return assessment, list(pool.values())

    @staticmethod
    def _summary(findings: dict[str, Any], band: str) -> str:
        n = findings.get("nodule", {})
        size = f"{n['diameter_mm']:g} mm " if n.get("diameter_mm") is not None else ""
        mal = findings.get("malignancy", {})
        score = f" (model probability {mal['probability']:.2f})" if mal.get("usable") else ""
        return (f"{size}{n.get('type', 'solid')} nodule, {n.get('context', 'incidental')} finding; "
                f"imaging risk band: {band}{score}.")
