"""Tiny synthetic dataset with the same files and columns as the real one, used only to test the training code
without the CT data (``python -m mosaic.imaging.train --smoke`` and the unit tests). Malignant "nodules" are
larger blobs with an irregular border, benign ones small and round, so a working pipeline learns something.
Nothing produced from it is a result."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import ATTR_COLS, PATCH_SIZE


def _blob(rng: np.random.Generator, radius: float, irregular: float) -> np.ndarray:
    c = PATCH_SIZE / 2 + rng.normal(0, 2, 3)
    z, y, x = np.mgrid[:PATCH_SIZE, :PATCH_SIZE, :PATCH_SIZE].astype(np.float32)
    d = np.sqrt((z - c[0]) ** 2 + (y - c[1]) ** 2 + (x - c[2]) ** 2)
    theta, phi = np.arctan2(y - c[1], x - c[2]), np.arctan2(z - c[0], x - c[2])
    r = radius * (1 + irregular * np.sin(5 * theta) * np.cos(3 * phi))
    patch = 0.15 + 0.6 / (1 + np.exp((d - r) * 1.5)) + rng.normal(0, 0.03, d.shape)
    return np.clip(patch, 0, 1).astype(np.float32)


def make_synthetic_dataset(out_dir: str | Path, n_lidc: int = 48, n_nsclc: int = 24, seed: int = 0) -> str:
    out_dir = Path(out_dir)
    (out_dir / "LIDC_patches").mkdir(parents=True, exist_ok=True)
    (out_dir / "NSCLC_patches").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_lidc):
        pid = f"LIDC-IDRI-{i // 2:04d}"
        median = float(rng.choice([1, 2, 3, 4, 5]))
        malignant = median > 3
        rel = f"LIDC_patches/{pid}_nodule{i % 2}.npz"
        np.savez_compressed(out_dir / rel, patch=_blob(rng, 9 if malignant else 4, 0.25 if malignant else 0.02))
        attrs = {a: float(rng.uniform(1, 5)) for a in ATTR_COLS}
        attrs.update(internalStructure=1.0, calcification=6.0 if malignant else 3.0,
                     spiculation=4.0 if malignant else 1.5)
        rows.append({"dataset": "LIDC-IDRI", "patient_id": pid, "series_uid": f"s{i // 2}", "nodule_idx": i % 2,
                     "patch_rel_path": rel, "malignancy_mean": median, "malignancy_median": median,
                     "num_readers": 1 + i % 4, **attrs,
                     "orig_spacing_x": 0.7, "orig_spacing_y": 0.7, "orig_spacing_z": 1.25})
    for i in range(n_nsclc):
        pid = f"R01-{i:03d}"
        egfr = int(rng.random() < 0.3)
        rel = f"NSCLC_patches/{pid}_tumor0.npz"
        np.savez_compressed(out_dir / rel, patch=_blob(rng, 12 + 3 * egfr, 0.2))
        rows.append({"dataset": "NSCLC-Radiogenomics", "patient_id": pid, "series_uid": f"n{i}", "nodule_idx": 0,
                     "patch_rel_path": rel, "histology_raw": "Adenocarcinoma",
                     "subtype_label": int(rng.choice([0, 0, 0, 1, 2])), "egfr_mut": egfr,
                     "kras_mut": int(rng.random() < 0.25), "alk_mut": float(rng.random() < 0.1) if i % 4 else np.nan,
                     "orig_spacing_x": 0.8, "orig_spacing_y": 0.8, "orig_spacing_z": 1.5})
    pd.DataFrame(rows).to_csv(out_dir / "master_metadata.csv", index=False)
    return str(out_dir)
