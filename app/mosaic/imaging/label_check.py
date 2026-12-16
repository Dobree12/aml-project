"""How the indeterminate LIDC nodules (median rating 3) behave in the out-of-fold predictions.

For the same models trained under the two label rules, the table gives the AUC on the nodules whose label does not
depend on the rule (median rating != 3, the Stage 2 cases), and whether the image models separate the rating-3
nodules from the benign and from the malignant ones. Usage, with the ``results_s3`` folders of the two runs:

    python -m mosaic.imaging.label_check --pessimistic <dir> --stage2 <dir> --out docs/tables/s3_label_rule_clear.tex
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

MODELS = [("small_3d_cnn", "Small 3D CNN"), ("resnet_10_3d", "ResNet-10 3D"), ("vit_3d", "ViT 3D"),
          ("deformable_vit_3d", "Deformable ViT 3D")]


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p))


def _patient_ci(y: np.ndarray, p: np.ndarray, groups: np.ndarray, n: int = 1000, seed: int = 0) -> tuple:
    """Bootstrap over patients (all nodules of a drawn patient are kept together)."""
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    rows = {g: np.where(groups == g)[0] for g in ug}
    out = []
    for _ in range(n):
        idx = np.concatenate([rows[g] for g in rng.choice(ug, len(ug))])
        if len(np.unique(y[idx])) == 2:
            out.append(_auc(y[idx], p[idx]))
    return tuple(np.percentile(out, [2.5, 97.5]))


def median_ratings(results_dir: str) -> pd.Series:
    """case_id -> median reader rating, from the master table the run used."""
    m = pd.read_csv(os.path.join(results_dir, "master_metadata_s3.csv"))
    m = m[m["dataset"] == "LIDC-IDRI"].copy()
    m["case_id"] = m["patch_file"].astype(str).str.split("/").str[-1].str.replace(".npz", "", regex=False)
    return m.drop_duplicates("case_id").set_index("case_id")["malignancy_median"]


def rating3_summary(results_dir: str, slug: str) -> dict:
    o = pd.read_csv(os.path.join(results_dir, f"oof_{slug}_stage_3_cv.csv"))
    o = o[o["dataset"] == "LIDC-IDRI"].copy()
    o["median"] = o["case_id"].map(median_ratings(results_dir))
    if o["median"].isna().any():
        raise ValueError(f"{slug}: {int(o['median'].isna().sum())} nodules without a rating")
    clear = o[o["median"] != 3]
    y = (clear["median"] > 3).astype(int).to_numpy()
    lo, hi = _patient_ci(y, clear["p_malignant"].to_numpy(), clear["patient_id"].to_numpy())
    low, mid = o[o["median"] <= 3], o[o["median"] >= 3]
    return {"n_clear": len(clear), "auc_clear": _auc(y, clear["p_malignant"].to_numpy()), "ci": (lo, hi),
            "auc_3_vs_benign": _auc((low["median"] == 3).astype(int).to_numpy(), low["p_malignant"].to_numpy()),
            "auc_malignant_vs_3": _auc((mid["median"] > 3).astype(int).to_numpy(), mid["p_malignant"].to_numpy()),
            "mean_p": {k: float(o.loc[sel, "p_malignant"].mean()) for k, sel in
                       (("<3", o["median"] < 3), ("=3", o["median"] == 3), (">3", o["median"] > 3))}}


def latex_table(pessimistic_dir: str, stage2_dir: str) -> str:
    lines = [r"\begin{tabular}{llcccc}", r"\toprule",
             r"\textbf{Model} & \textbf{Trained with} & \textbf{AUC, rating $\neq$ 3 [95\% CI]} & "
             r"\textbf{AUC, 3 vs $<$3} & \textbf{AUC, $>$3 vs 3} & \textbf{Mean $p$: $<$3 / 3 / $>$3} \\",
             r"\midrule"]
    for slug, name in MODELS:
        for rule, d in (("pessimistic labels", pessimistic_dir), ("Stage 2 labels", stage2_dir)):
            s = rating3_summary(d, slug)
            mp = s["mean_p"]
            lines.append(f"{name} & {rule} & {s['auc_clear']:.3f} [{s['ci'][0]:.3f}, {s['ci'][1]:.3f}] & "
                         f"{s['auc_3_vs_benign']:.3f} & {s['auc_malignant_vs_3']:.3f} & "
                         f"{mp['<3']:.2f} / {mp['=3']:.2f} / {mp['>3']:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pessimistic", required=True, help="results_s3 of the run with pessimistic labels")
    ap.add_argument("--stage2", required=True, help="results_s3 of the run with the Stage 2 labels")
    ap.add_argument("--out", help="write the LaTeX table here (default: print it)")
    a = ap.parse_args(argv)
    tex = latex_table(a.pessimistic, a.stage2)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(tex)
    print(tex)


if __name__ == "__main__":
    main()
