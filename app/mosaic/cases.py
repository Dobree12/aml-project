"""Loading cases (nodules) from the project's metadata tables.

Labels (malignancy rating, histology, mutations) are deliberately NOT copied into ``CaseInput``: the
agents must never see the reference standard. ``reference_labels`` returns them separately for
evaluation.
"""
from __future__ import annotations

import csv
import os
from pathlib import Path

from .contracts import ATTRIBUTE_NAMES, CaseInput

APP_DIR = Path(__file__).resolve().parent.parent
DEFAULT_TABLE = APP_DIR / "data" / "master_metadata.csv"
DATA_DIR = Path(os.environ.get("MOSAIC_DATA_DIR", APP_DIR / "data"))

LABEL_COLUMNS = ("malignancy_mean", "malignancy_std", "malignancy_median", "malignancy_ratings",
                 "malignancy_binary", "histology_raw", "subtype_label", "egfr_mut", "kras_mut", "alk_mut")


def _case_id(row: dict) -> str:
    rel = row.get("patch_rel_path") or row.get("patch_file") or f"{row['patient_id']}_{row.get('nodule_idx', 0)}"
    return Path(rel.replace("\\", "/")).stem


def load_cases(table: str | Path = DEFAULT_TABLE) -> dict[str, CaseInput]:
    cases = {}
    with open(table, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cid = _case_id(row)
            rel = (row.get("patch_rel_path") or "").replace("\\", "/")
            patch = DATA_DIR / rel if rel else None
            metadata = {k: float(row[k]) for k in ATTRIBUTE_NAMES if row.get(k) not in (None, "")}
            for k in ("orig_spacing_x", "orig_spacing_y", "orig_spacing_z", "num_readers"):
                if row.get(k) not in (None, ""):
                    metadata[k] = float(row[k])
            cases[cid] = CaseInput(case_id=cid, patient_id=row["patient_id"], dataset=row.get("dataset", ""),
                                   nodule_idx=int(float(row.get("nodule_idx") or 0)),
                                   patch_path=str(patch) if patch and patch.exists() else None,
                                   metadata=metadata)
    return cases


def reference_labels(table: str | Path = DEFAULT_TABLE) -> dict[str, dict[str, str]]:
    with open(table, encoding="utf-8") as f:
        return {_case_id(r): {k: r.get(k, "") for k in LABEL_COLUMNS} for r in csv.DictReader(f)}
