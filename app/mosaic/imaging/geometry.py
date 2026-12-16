"""Where each LIDC-IDRI nodule is and how big it is, from the readers' contours (pylidc annotation database).

No image is needed: pylidc stores the contours and the scan geometry. The nodules are grouped exactly as in the
Stage 2 extraction (``scan.cluster_annotations()`` on the first scan of the patient, 50% consensus bounding
box), so ``(patient_id, nodule_idx)`` matches the patch files. Per nodule:

* ``diameter_mm``: mean over the readers of pylidc's ``Annotation.diameter`` (largest axial diameter);
* ``volume_mm3``: mean over the readers of the annotated volume;
* ``bbox_{x,y,z}_mm``: extent of the 50% consensus bounding box, the box that the patch is centred on;
* ``malignancy_median`` and ``readers``: the label input and the number of readers.

The app uses ``diameter_mm`` as the nodule size for the guideline rules when the user does not give one, and
the experiments use the box to check that the nodule fits in the crop and to score the Grad-CAM maps.

Run: ``python -m mosaic.imaging.geometry --first 1 --last 150 --out data/lidc_nodule_geometry.csv``
(needs ``pip install pylidc``).
"""
from __future__ import annotations

import argparse
import configparser
import warnings

import numpy as np
import pandas as pd

COLUMNS = ["patient_id", "nodule_idx", "readers", "malignancy_median", "diameter_mm", "volume_mm3",
           "bbox_x_mm", "bbox_y_mm", "bbox_z_mm", "pixel_spacing", "slice_spacing"]


def _pylidc():
    """pylidc 0.2.3 still uses names removed from configparser and numpy; restore them before importing it."""
    if not hasattr(configparser, "SafeConfigParser"):
        configparser.SafeConfigParser = configparser.ConfigParser
    for name, value in (("int", int), ("bool", bool), ("float", float)):
        if not hasattr(np, name):
            setattr(np, name, value)
    warnings.filterwarnings("ignore", module="pylidc")
    import pylidc as pl
    from pylidc.utils import consensus
    return pl, consensus


def lidc_nodule_geometry(patient_ids) -> pd.DataFrame:
    pl, consensus = _pylidc()
    rows = []
    for pid in patient_ids:
        scan = pl.query(pl.Scan).filter(pl.Scan.patient_id == pid).first()
        if scan is None:
            continue
        for n_idx, cluster in enumerate(scan.cluster_annotations()):
            _, cbbox, _ = consensus(cluster, clevel=0.5)
            extent = np.array([s.stop - s.start for s in cbbox], float)            # rows, columns, slices
            extent_mm = extent * np.array([scan.pixel_spacing, scan.pixel_spacing, scan.slice_spacing])
            rows.append({"patient_id": pid, "nodule_idx": n_idx, "readers": len(cluster),
                         "malignancy_median": float(np.median([a.malignancy for a in cluster])),
                         "diameter_mm": float(np.mean([a.diameter for a in cluster])),
                         "volume_mm3": float(np.mean([a.volume for a in cluster])),
                         "bbox_x_mm": extent_mm[1], "bbox_y_mm": extent_mm[0], "bbox_z_mm": extent_mm[2],
                         "pixel_spacing": float(scan.pixel_spacing), "slice_spacing": float(scan.slice_spacing)})
    return pd.DataFrame(rows, columns=COLUMNS)


def lesion_box_in_crop(frame: pd.DataFrame, crop: int = 48) -> np.ndarray:
    """(N, 3, 2) voxel ranges (z, y, x) of the consensus box in the centre crop of a 1 mm patch that is centred
    on the box, as in the Stage 2 extraction; clipped to the crop."""
    half = frame[["bbox_z_mm", "bbox_y_mm", "bbox_x_mm"]].to_numpy(float) / 2.0
    lo = np.clip(np.floor(crop / 2 - half), 0, crop).astype(int)
    hi = np.clip(np.ceil(crop / 2 + half), 0, crop).astype(int)
    return np.stack([lo, np.maximum(hi, lo + 1)], axis=-1)


# NSCLC-Radiogenomics on IDC has several segmentations per patient; the same order as the v3 extraction
# (AML_S2.ipynb): the original expert ones first, the AI segmentation of the FDG tumour on the PET/CT last.
NSCLC_SEG_SOURCES = [("expert (original collection)", ("3d slicer", "epad")),
                     ("AI, corrected by a reader", ("corrected",)),
                     ("AI, lung nodule", ("nodule ai",)),
                     ("AI, FDG tumour (PET/CT)", ("fdg",))]


def nsclc_seg_source(description) -> str:
    d = str(description).lower()
    for name, keys in NSCLC_SEG_SOURCES:
        if any(k in d for k in keys):
            return name
    return "other"


def main(argv=None):
    ap = argparse.ArgumentParser(description="LIDC-IDRI nodule size and position from the annotations.")
    ap.add_argument("--first", type=int, default=1)
    ap.add_argument("--last", type=int, default=150)
    ap.add_argument("--out", default="data/lidc_nodule_geometry.csv")
    args = ap.parse_args(argv)
    df = lidc_nodule_geometry([f"LIDC-IDRI-{k:04d}" for k in range(args.first, args.last + 1)])
    df.to_csv(args.out, index=False, float_format="%.3f")
    print(f"{len(df)} nodules from {df['patient_id'].nunique()} patients -> {args.out}")


if __name__ == "__main__":
    main()
