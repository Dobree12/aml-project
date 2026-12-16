"""Patch table and PyTorch dataset for the Stage 3 experiments.

The labels and preprocessing are the Stage 2 ones (report Section 4.1), so the results are comparable:

* malignancy: median of the LIDC readers' ratings, < 3 benign, > 3 malignant, = 3 excluded;
  NSCLC tumours get no malignancy label (otherwise the dataset itself would be a shortcut);
* semantic attributes: reader means, scaled to [0, 1] with ``ATTR_RANGES``;
* subtype (0 adenocarcinoma, 1 squamous, 2 other / NOS) and EGFR / KRAS / ALK status for NSCLC-Radiogenomics;
* a mask per task, so every loss and metric uses only the cases that have the label.

What is new in Stage 3:

* ``load_table(..., nsclc_v2=True)`` replaces the NSCLC-Radiogenomics patches with the corrected
  re-extraction (``NSCLC_patches_v2``: tumour segment of the SEG object, referenced CT series), keeping the
  patient-level labels;
* patches with implausible acquisition parameters (``suspicious``) are excluded from every task, not only
  from the multi-task model.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from ..contracts import ATTRIBUTE_NAMES, BIOMARKERS, SUBTYPES

ATTR_COLS = list(ATTRIBUTE_NAMES)
BIO_COLS = ["egfr_mut", "kras_mut", "alk_mut"]
BIO_NAMES = list(BIOMARKERS)
SUB_NAMES = list(SUBTYPES)
MASK_COLS = ["mask_mal", "mask_attr", "mask_sub", "mask_egfr_mut", "mask_kras_mut", "mask_alk_mut"]
ATTR_RANGES = {c: (1.0, 5.0) for c in ATTR_COLS}
ATTR_RANGES.update({"internalStructure": (1.0, 4.0), "calcification": (1.0, 6.0)})
ATTR_LO = np.array([ATTR_RANGES[c][0] for c in ATTR_COLS], dtype=np.float32)
ATTR_SPAN = np.array([ATTR_RANGES[c][1] - ATTR_RANGES[c][0] for c in ATTR_COLS], dtype=np.float32)

PATCH_SIZE = 64
CROP = 48
NSCLC = "NSCLC-Radiogenomics"
LIDC = "LIDC-IDRI"


def case_id(rel_path: str) -> str:
    """Case id used everywhere in the app: the patch file name without extension."""
    return Path(str(rel_path)).stem


def normalise_patch_path(path) -> str:
    parts = str(path).replace("\\", "/").split("/")
    while len(parts) > 2 and parts[0] == parts[1]:
        parts = parts[1:]
    return "/".join(parts)


NSCLC_EXTRACTIONS = ("NSCLC_patches_v3", "NSCLC_patches_v2")   # newest first


def _nsclc_v2(base_dir: str, frame: pd.DataFrame) -> pd.DataFrame | None:
    """NSCLC rows from the newest re-extraction (v3: expert segmentation first, with the SEG source and the
    tumour extent; v2: first tumour SEG found), with the patient-level labels taken from ``frame``."""
    for folder in NSCLC_EXTRACTIONS:
        csv_path = os.path.join(base_dir, folder, "nsclc_patches_metadata.csv")
        if os.path.exists(csv_path):
            break
    else:
        return None
    v2 = pd.read_csv(csv_path).assign(nsclc_extraction=folder)
    label_cols = ["patient_id", "histology_raw", "subtype_label"] + BIO_COLS
    labels = (frame.loc[frame["dataset"] == NSCLC, [c for c in label_cols if c in frame.columns]]
              .drop_duplicates("patient_id"))
    return v2.merge(labels, on="patient_id", how="left")


LABEL_RULES = {
    "pessimistic": "median rating >= 3 is malignant (the indeterminate nodules count as malignant)",
    "exclude3": "median rating < 3 benign, > 3 malignant, = 3 excluded (Stage 2)",
}


def malignancy_label(rating: pd.Series, rule: str = "pessimistic") -> np.ndarray:
    """Binary malignancy label from the median reader rating (1-5); NaN when the rule gives no label."""
    if rule == "pessimistic":
        return np.where(rating.isna(), np.nan, (rating >= 3.0).astype(float))
    if rule == "exclude3":
        return np.where(rating.isna() | np.isclose(rating, 3.0), np.nan, (rating > 3.0).astype(float))
    raise ValueError(f"unknown label rule {rule!r}; choose from {list(LABEL_RULES)}")


def load_table(base_dir: str, table: str | None = None, nsclc_v2: bool = True,
               drop_suspicious: bool = True, check_files: bool = True, label_rule: str = "pessimistic") -> pd.DataFrame:
    """Metadata of every usable patch, with labels and task masks.

    ``table`` defaults to ``<base_dir>/master_metadata.csv``. If the table has ``malignancy_median`` (written by
    Stage 2 into ``master_metadata_s2.csv``) it is used; otherwise the reader *mean* is used and a warning is
    printed, because the two labels differ for a few nodules. ``label_rule`` (``LABEL_RULES``): by default a
    median rating of 3 ("indeterminate") counts as malignant, the cautious choice for a screening aid; Stage 2
    excluded these nodules."""
    df = pd.read_csv(table or os.path.join(base_dir, "master_metadata.csv"))
    if "patch_rel_path" not in df.columns:
        df["patch_rel_path"] = np.nan
    if "patch_file" in df.columns:
        from_file = df["patch_rel_path"].isna() & df["patch_file"].notna()
        df.loc[from_file, "patch_rel_path"] = "LIDC_patches/" + df.loc[from_file, "patch_file"]

    v2 = _nsclc_v2(base_dir, df) if nsclc_v2 else None
    if v2 is not None:
        df = pd.concat([df[df["dataset"] != NSCLC], v2], ignore_index=True)
        print(f"NSCLC-Radiogenomics: using {v2['nsclc_extraction'].iloc[0]} ({len(v2)} tumours)")
    elif nsclc_v2:
        print("NSCLC-Radiogenomics: no re-extraction (NSCLC_patches_v3 / _v2) found, keeping the Stage 2 patches")

    df["patch_rel_path"] = df["patch_rel_path"].map(normalise_patch_path)
    df["case_id"] = df["patch_rel_path"].map(case_id)
    if check_files:
        exists = df["patch_rel_path"].map(lambda p: os.path.exists(os.path.join(base_dir, p)))
        if (~exists).any():
            print(f"Patches listed but missing on disk (dropped): {int((~exists).sum())}")
        df = df[exists]

    is_lidc = df["dataset"] == LIDC
    if "malignancy_median" in df.columns:
        rating = df["malignancy_median"]
    else:
        print("WARNING: no malignancy_median column, the label uses the mean rating (Stage 1 definition)")
        rating = df["malignancy_mean"]
    df["malignancy_binary"] = np.where(is_lidc, malignancy_label(rating, label_rule), np.nan)
    for col in ["subtype_label"] + BIO_COLS + ATTR_COLS:
        if col not in df.columns:
            df[col] = np.nan
    df["mask_mal"] = df["malignancy_binary"].notna().astype(np.float32)
    df["mask_attr"] = df[ATTR_COLS].notna().all(axis=1).astype(np.float32)
    df["mask_sub"] = df["subtype_label"].notna().astype(np.float32)
    for b in BIO_COLS:
        df[f"mask_{b}"] = df[b].notna().astype(np.float32)

    df["suspicious"] = (df["orig_spacing_z"] < 0.5) | (df["orig_spacing_x"] > 1.5)
    if drop_suspicious and df["suspicious"].any():
        print(f"Patches with implausible spacing (dropped): {df.groupby('dataset')['suspicious'].sum().to_dict()}")
        df = df[~df["suspicious"]]
    df = df.reset_index(drop=True)
    df.attrs["label_rule"] = label_rule
    return df


class PatchCache(dict):
    """rel_path -> float16 patch; drops patches whose shape is not 64^3."""

    def __init__(self, base_dir: str):
        super().__init__()
        self.base_dir = base_dir

    def load(self, rel_path: str) -> np.ndarray:
        if rel_path not in self:
            self[rel_path] = np.load(os.path.join(self.base_dir, rel_path))["patch"].astype(np.float16)
        return self[rel_path]

    def filter_shape(self, frame: pd.DataFrame) -> pd.DataFrame:
        ok = frame["patch_rel_path"].map(lambda p: self.load(p).shape == (PATCH_SIZE,) * 3)
        if (~ok).any():
            print(f"Patches with a wrong shape (dropped): {int((~ok).sum())}")
        return frame[ok].reset_index(drop=True)


def crop_and_augment(p: np.ndarray, augment: bool, crop: int = CROP, rng: np.random.Generator | None = None):
    """Stage 2 augmentation: random 48^3 crop, flips along the three axes, a random 90 degree rotation in the
    axial plane and +-10% contrast / +-0.05 brightness jitter. Evaluation uses the centre crop."""
    rng = rng or np.random.default_rng()
    margin = p.shape[0] - crop
    z, y, x = rng.integers(0, margin + 1, size=3) if augment else (margin // 2,) * 3
    p = p[z:z + crop, y:y + crop, x:x + crop]
    if augment:
        for axis in range(3):
            if rng.random() < 0.5:
                p = np.flip(p, axis=axis)
        p = np.rot90(p, k=int(rng.integers(4)), axes=(1, 2))
        p = np.clip(p * rng.uniform(0.9, 1.1) + rng.uniform(-0.05, 0.05), 0.0, 1.0)
    return np.ascontiguousarray(p, dtype=np.float32)


class PatchDataset(Dataset):
    """Returns the crop and every target with its mask (the multi-task batch format of Stage 2).
    Single-task training simply uses ``x`` and ``mal``."""

    def __init__(self, frame: pd.DataFrame, cache: PatchCache, augment: bool, crop: int = CROP):
        self.paths = frame["patch_rel_path"].tolist()
        self.cache, self.augment, self.crop = cache, augment, crop
        self.mal = frame["malignancy_binary"].fillna(0).astype(np.float32).values
        attrs = (frame[ATTR_COLS].values.astype(np.float32) - ATTR_LO) / ATTR_SPAN
        self.attr = np.nan_to_num(np.clip(attrs, 0, 1)).astype(np.float32)
        self.sub = frame["subtype_label"].fillna(0).astype(int).values
        self.bio = np.nan_to_num(frame[BIO_COLS].values.astype(np.float32))
        self.masks = frame[MASK_COLS].values.astype(np.float32)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        x = crop_and_augment(self.cache.load(self.paths[i]).astype(np.float32), self.augment, self.crop)
        return {"x": torch.from_numpy(x[None]), "mal": torch.tensor(self.mal[i]),
                "attr": torch.from_numpy(self.attr[i]), "sub": torch.tensor(self.sub[i]),
                "bio": torch.from_numpy(self.bio[i]), "masks": torch.from_numpy(self.masks[i])}


def denormalise_attributes(a: np.ndarray) -> np.ndarray:
    """[0, 1] head output -> rating scale of each attribute."""
    return ATTR_LO + np.asarray(a, dtype=np.float32) * ATTR_SPAN
