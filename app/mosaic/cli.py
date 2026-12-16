"""Command line interface.

    python -m mosaic cases                                   # list available cases
    python -m mosaic run LIDC-IDRI-0001_nodule0 --diameter-mm 9 --context incidental
    python -m mosaic run <case> --predictions data/predictions_s3.csv --reasoner claude
    python -m mosaic batch --n 40                            # system-level evaluation over many cases
    python -m mosaic review runs/<case>/<run_id> --decision accepted --reviewer "Dr. X"
    python -m mosaic.rag.evaluate                            # retrieval metrics

Imaging models, in order of preference: --predictions (CSV exported from Colab), --weights (PyTorch
checkpoint, needs torch and the patch files), otherwise the demo stand-ins (demo mode).
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

from .cases import DEFAULT_TABLE, load_cases
from .imaging.demo import DemoAttributeModel, PrecomputedModel, PrevalencePriorModel
from .orchestrator import Orchestrator, review
from .rag import build_retriever
from .reasoning.rule_based import RuleBasedReasoner
from .report import render_markdown

APP_DIR = Path(__file__).resolve().parent.parent


def build_orchestrator(args) -> Orchestrator:
    demo = False
    if args.predictions:
        src = PrecomputedModel(args.predictions)
        mal, bio = src.malignancy, src.biopsy
    elif args.weights:
        from .imaging.adapters import TorchMalignancyModel, TorchVirtualBiopsyModel
        mal = TorchMalignancyModel(args.weights, threshold=args.threshold)
        bio = TorchVirtualBiopsyModel(args.multitask_weights) if args.multitask_weights else PrevalencePriorModel()
    else:
        mal, bio, demo = DemoAttributeModel(), PrevalencePriorModel(), True
    retriever = build_retriever(args.retriever)
    if args.reasoner == "claude":
        from .reasoning.claude import ClaudeReasoner
        reasoner = ClaudeReasoner()
    else:
        reasoner = RuleBasedReasoner()
    return Orchestrator(mal, bio, retriever, reasoner, demo_mode=demo or args.demo)


def clinical_from_args(args, case) -> dict:
    clinical = {"context": args.context, "patient_risk": args.risk}
    if args.diameter_mm is not None:
        clinical["diameter_mm"], clinical["size_source"] = float(args.diameter_mm), "entered by the user"
    elif case.metadata.get("diameter_mm") is not None:
        clinical["diameter_mm"] = round(float(case.metadata["diameter_mm"]), 1)
        clinical["size_source"] = "largest axial diameter from the readers' contours, not measured by the system"
    if args.type:
        clinical["type"] = args.type
    return clinical


def add_model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--table", default=str(DEFAULT_TABLE), help="metadata CSV with the cases")
    p.add_argument("--predictions", help="predictions CSV exported by the training notebook")
    p.add_argument("--weights", help="PyTorch malignancy checkpoint (.pt)")
    p.add_argument("--multitask-weights", help="PyTorch multi-task checkpoint (.pt)")
    p.add_argument("--threshold", type=float, default=0.5, help="decision threshold for --weights")
    p.add_argument("--retriever", choices=["bm25", "dense", "hybrid"], default="bm25")
    p.add_argument("--reasoner", choices=["rule", "claude"], default="rule")
    p.add_argument("--demo", action="store_true", help="accept unvalidated models (illustration only)")
    p.add_argument("--context", choices=["incidental", "screening"], default="incidental")
    p.add_argument("--risk", choices=["low", "high", "unknown"], default="unknown")
    p.add_argument("--type", choices=["solid", "part-solid", "ground-glass"])
    p.add_argument("--diameter-mm", type=float)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mosaic", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cases", help="list cases")
    c.add_argument("--table", default=str(DEFAULT_TABLE))
    c.add_argument("--limit", type=int, default=20)
    r = sub.add_parser("run", help="run the agents on one case")
    r.add_argument("case_id")
    add_model_args(r)
    r.add_argument("--no-save", action="store_true")
    b = sub.add_parser("batch", help="run many cases and summarise the system behaviour")
    add_model_args(b)
    b.add_argument("--n", type=int, default=40)
    b.add_argument("--dataset", default="LIDC-IDRI")
    b.add_argument("--out", help="summary JSON (default: ../mosaic_s3_output/results_s3/agents_batch_<reasoner>.json)")
    v = sub.add_parser("review", help="record the radiologist's decision on a saved draft")
    v.add_argument("run_dir")
    v.add_argument("--decision", choices=["accepted", "edited", "rejected"], required=True)
    v.add_argument("--reviewer", required=True)
    v.add_argument("--comment", default="")
    v.add_argument("--edit", action="append", help="edited recommendation (repeat for several)")
    args = parser.parse_args(argv)

    if args.cmd == "cases":
        cases = load_cases(args.table)
        print(f"{len(cases)} cases")
        for cid, case in list(cases.items())[:args.limit]:
            print(f"  {cid:<32} {case.dataset:<22} patch {'yes' if case.patch_path else 'no'}")
        return 0

    if args.cmd == "review":
        print(json.dumps(review(args.run_dir, args.decision, args.reviewer, args.comment, args.edit), indent=2))
        return 0

    cases = load_cases(args.table)
    orch = build_orchestrator(args)

    if args.cmd == "run":
        if args.case_id not in cases:
            print(f"unknown case {args.case_id}; see `python -m mosaic cases`", file=sys.stderr)
            return 2
        case = cases[args.case_id]
        state = orch.run(case, clinical_from_args(args, case))
        print(render_markdown(state.report))
        if not args.no_save:
            print(f"Saved to {orch.save(state)}")
        return 0

    # batch
    selected = [c for c in cases.values() if c.dataset == args.dataset][:args.n]
    rows, bands, abstained, skipped = [], Counter(), Counter(), 0
    for case in selected:
        state = orch.run(case, clinical_from_args(args, case))
        q = state.report["quality"]
        rows.append(q | {"removed": len(state.report["removed_recommendations"]), "errors": len(state.errors)})
        bands[state.assessment.risk_band] += 1
        vb = state.findings.get("virtual_biopsy", {})
        if vb.get("status") == "run":
            abstained.update(h for h, v in vb["heads"].items() if not v["usable"])
        else:
            skipped += 1
    summary = {
        "cases": len(rows), "reasoner": orch.reasoner.name, "demo_mode": orch.demo_mode,
        "mean_recommendations": statistics.mean(r["recommendations_in"] for r in rows),
        "cited_recommendations": statistics.mean(r["cited_recommendations"] for r in rows),
        "valid_citations": statistics.mean(r["valid_citations"] for r in rows),
        "lexical_support": statistics.mean(r["lexical_support"] for r in rows),
        "removed_by_guard": sum(r["removed"] for r in rows),
        "cases_with_errors": sum(1 for r in rows if r["errors"]),
        "risk_bands": dict(bands), "virtual_biopsy_skipped": skipped, "heads_abstained": dict(abstained),
    }
    print(json.dumps(summary, indent=2))
    out = Path(args.out) if args.out else (APP_DIR.parent / "mosaic_s3_output" / "results_s3"
                                           / f"agents_batch_{args.reasoner}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    print("Saved", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
