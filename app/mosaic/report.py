"""Draft report: citation guard, quality checks and Markdown rendering."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from .contracts import ClinicalAssessment, Recommendation, to_dict
from .rag.evaluate import citation_validity, report_support

if TYPE_CHECKING:
    from .agents import CaseState

DISCLAIMER = ("Research prototype (Advanced Machine Learning course project). Not a medical device. "
              "This draft must be reviewed, edited or rejected by a radiologist; it is not a diagnosis.")


def build_report(state: "CaseState", provenance: dict[str, Any]) -> dict[str, Any]:
    a = state.assessment
    assert a is not None, "the reasoning agent must run before the report agent"
    allowed = {e.id: e for e in state.allowed_evidence}

    validity = citation_validity(a, state.allowed_evidence)   # measured before the guard
    kept, removed = [], []
    for r in a.recommendations:
        valid = [c for c in r.citations if c in allowed]
        invalid = [c for c in r.citations if c not in allowed]
        if valid:
            kept.append({"text": r.text, "citations": valid, "dropped_citations": invalid})
        else:
            removed.append({"text": r.text, "citations": r.citations,
                            "reason": "no citation to a retrieved passage"})

    cited_ids = list(dict.fromkeys(c for r in kept for c in r["citations"]))
    ref_number = {cid: i + 1 for i, cid in enumerate(cited_ids)}
    guarded = ClinicalAssessment(summary=a.summary, risk_band=a.risk_band, reasoner=a.reasoner,
                                 recommendations=[Recommendation(r["text"], r["citations"]) for r in kept])
    support = report_support(guarded, state.allowed_evidence)
    return {
        "case_id": state.case.case_id,
        "patient_id": state.case.patient_id,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "DRAFT - pending radiologist review",
        "demo_mode": provenance.get("demo_mode", False),
        "clinical_input": state.clinical,
        "findings": state.findings,
        "assessment": {"summary": a.summary, "risk_band": a.risk_band, "needs_second_read": a.needs_second_read,
                       "caveats": a.caveats, "reasoner": a.reasoner},
        "recommendations": [{**r, "refs": [ref_number[c] for c in r["citations"]]} for r in kept],
        "removed_recommendations": removed,
        "references": [{"n": ref_number[c], **to_dict(allowed[c])} for c in cited_ids],
        "quality": {"recommendations_in": validity["recommendations"],
                    "cited_recommendations": round(validity["cited_recommendations"], 3),
                    "valid_citations": round(validity["valid_citations"], 3),
                    "lexical_support": round(support["supported_share"], 3)},
        "errors": state.errors,
        "provenance": provenance,
        "disclaimer": DISCLAIMER,
    }


def _pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def render_markdown(rep: dict[str, Any]) -> str:
    f, a = rep["findings"], rep["assessment"]
    mal, nod = f.get("malignancy", {}), f.get("nodule", {})
    lines = [f"# Draft report - {rep['case_id']}", "",
             f"**Status:** {rep['status']}  ", f"**Patient:** {rep['patient_id']}  ",
             f"**Created:** {rep['created']}", ""]
    if rep.get("demo_mode"):
        lines += ["> **DEMO MODE** - an unvalidated stand-in model produced the imaging findings. "
                  "The numbers below illustrate the workflow only.", ""]
    lines += ["## Nodule", "",
              f"- Size: {str(nod.get('diameter_mm')) + ' mm' if nod.get('diameter_mm') is not None else 'not provided'}"
              + (f" ({nod['size_source']})" if nod.get("diameter_mm") is not None and nod.get("size_source") else ""),
              f"- Type: {nod.get('type')}  |  Context: {nod.get('context')}  |  Patient risk: {nod.get('patient_risk')}",
              "", "## Imaging findings (Image Analysis Agent)", ""]
    if mal.get("usable"):
        lines += [f"- Malignancy probability: **{mal['probability']:.2f}** (threshold {mal['threshold']:.2f}, "
                  f"spread {mal['uncertainty']:.2f}) -> {'above' if mal['predicted_malignant'] else 'below'} "
                  "threshold"]
    else:
        lines += ["- Malignancy probability: **withheld**"]
    lines += [f"- Model: {mal.get('model')} - {mal.get('reliability')}"]
    if mal.get("saliency_path"):
        lines += [f"- Saliency map: `{mal['saliency_path']}`"]
    if f.get("attributes"):
        lines += ["- Attributes: " + ", ".join(f"{k} {v:g}" for k, v in f["attributes"].items())]
    lines += ["", "## Virtual biopsy (Biomarker Agent)", ""]
    vb = f.get("virtual_biopsy", {})
    if vb.get("status") == "run":
        for head, h in vb["heads"].items():
            if h["usable"]:
                value = (", ".join(f"{k} {v:.2f}" for k, v in h["value"].items()) if isinstance(h["value"], dict)
                         else f"{h['value']:.2f}")
                lines.append(f"- {head}: {value} ({h['reason']})")
            else:
                lines.append(f"- {head}: **abstained** - {h['reason']}")
    else:
        lines.append(f"- Not run: {vb.get('reason', 'n/a')}")
    lines += ["", f"## Assessment ({a['reasoner']})", "", a["summary"], "",
              f"Risk band: **{a['risk_band']}**" + ("  |  **Second read advised**" if a["needs_second_read"] else ""),
              "", "### Recommendations", ""]
    for i, r in enumerate(rep["recommendations"], 1):
        lines.append(f"{i}. {r['text']} " + "".join(f"[{n}]" for n in r["refs"]))
    if not rep["recommendations"]:
        lines.append("_No recommendation passed the citation check._")
    if rep["removed_recommendations"]:
        lines += ["", "Removed by the citation guard (no supporting passage):"]
        lines += [f"- ~~{r['text']}~~" for r in rep["removed_recommendations"]]
    if a["caveats"]:
        lines += ["", "### Caveats", ""] + [f"- {c}" for c in a["caveats"]]
    lines += ["", "### References", ""]
    for ref in rep["references"]:
        lines.append(f"[{ref['n']}] {ref['title']} ({ref['source']}). {ref['url']}")
    q = rep["quality"]
    lines += ["", "## Quality checks", "",
              f"- Recommendations with a citation: {_pct(q['cited_recommendations'])}; valid citations: "
              f"{_pct(q['valid_citations'])}; lexical support (proxy): {_pct(q['lexical_support'])}"]
    if rep["errors"]:
        lines += [f"- Errors: {'; '.join(rep['errors'])}"]
    p = rep["provenance"]
    lines += ["", "## Provenance", "",
              f"- System {p.get('system_version')}, run {p.get('run_id')}",
              f"- Models: {p.get('malignancy_model')} / {p.get('biopsy_model')}",
              f"- Retriever: {p.get('retriever')} ({p.get('corpus_size')} passages); reasoner: {p.get('reasoner')}",
              "", "---", f"_{rep['disclaimer']}_", ""]
    return "\n".join(lines)
