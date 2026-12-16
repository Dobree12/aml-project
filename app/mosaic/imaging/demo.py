"""Model implementations that run without PyTorch.

* ``PrecomputedModel`` - reads the predictions that the trained networks wrote on Colab
  (``predictions.csv`` from ``AML_S3_imaging.ipynb``). This is how the real CNN/ViT results reach the
  agents on a laptop without a GPU.
* ``DemoAttributeModel`` / ``PrevalencePriorModel`` - stand-ins for demos and tests. They are clearly
  named so the report shows that no image model was used.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

from ..contracts import (ATTRIBUTE_NAMES, BIOMARKERS, SUBTYPES, CaseInput, MalignancyPrediction,
                         VirtualBiopsyPrediction)


def _sigmoid(z: float) -> float:
    return 1 / (1 + math.exp(-z))


class DemoAttributeModel:
    """Logistic score over the *radiologists'* semantic attributes stored in the metadata.

    NOT an image model and not validated: it exists so the agent pipeline can be demonstrated without
    the trained weights. The weights follow the Stage 2 correlations (spiculation, lobulation, subtlety
    and absent calcification increase the score, a sharp margin lowers it)."""

    name = "demo-reader-attributes (NOT an image model)"
    WEIGHTS = {"spiculation": 0.8, "lobulation": 0.7, "subtlety": 0.45, "margin": -0.35}
    INTERCEPT = -3.2

    def _score(self, a: dict[str, float], scale: float = 1.0, shift: float = 0.0) -> float:
        z = self.INTERCEPT + shift
        z += scale * sum(w * (a.get(k, 1.0) - 1.0) for k, w in self.WEIGHTS.items())
        z += scale * 1.2 * (a.get("calcification", 6.0) - 1.0) / 5.0      # 6 = no calcification
        return _sigmoid(z)

    def predict(self, case: CaseInput) -> MalignancyPrediction:
        attrs = {k: float(case.metadata[k]) for k in ATTRIBUTE_NAMES if case.metadata.get(k) not in (None, "")}
        if not attrs:
            raise ValueError(f"{case.case_id}: the demo model needs the semantic attributes in the metadata")
        p = self._score(attrs)
        # spread of the score under perturbed weights, used as a stand-in for model uncertainty
        samples = [self._score(attrs, s, d) for s in (0.8, 0.9, 1.1, 1.2) for d in (-0.3, 0.3)]
        mean = sum(samples) / len(samples)
        std = (sum((x - mean) ** 2 for x in samples) / len(samples)) ** 0.5
        return MalignancyPrediction(probability=round(p, 4), threshold=0.5, uncertainty=round(std, 4),
                                    attributes=attrs, model_name=self.name)


class PrevalencePriorModel:
    """Returns the class frequencies of the NSCLC-Radiogenomics training cohort for every case,
    i.e. a model that knows nothing about the image (the chance-level reference)."""

    name = "prevalence-prior (no image information)"
    SUBTYPE_PRIOR = {"adenocarcinoma": 160 / 198, "squamous": 34 / 198, "other / NOS": 4 / 198}
    BIOMARKER_PRIOR = {"EGFR": 39 / 161, "KRAS": 36 / 160, "ALK": 2 / 150}

    def predict(self, case: CaseInput) -> VirtualBiopsyPrediction:
        return VirtualBiopsyPrediction(subtype_probs={k: round(v, 4) for k, v in self.SUBTYPE_PRIOR.items()},
                                       biomarker_probs={k: round(v, 4) for k, v in self.BIOMARKER_PRIOR.items()},
                                       model_name=self.name)


class PrecomputedModel:
    """Implements both MalignancyModel and VirtualBiopsyModel from a predictions CSV.

    Expected columns (written by ``mosaic.imaging.train.export_predictions``): case_id, model,
    p_malignant, threshold, uncertainty, attr_<name> (8), sub_<subtype> (3), bio_<marker> (3),
    saliency_path, and optionally biopsy_model when subtype and biomarkers come from another model than the
    malignancy probability. Missing columns are simply not reported."""

    def __init__(self, csv_path: str | Path):
        self.path = Path(csv_path)
        with open(self.path, encoding="utf-8") as f:
            self.rows = {r["case_id"]: r for r in csv.DictReader(f)}
        first = next(iter(self.rows.values()), {})
        self.name = f"precomputed:{first.get('model', self.path.stem)}"
        self.biopsy_name = f"precomputed:{first.get('biopsy_model') or first.get('model', self.path.stem)}"

    def _row(self, case: CaseInput) -> dict[str, str]:
        if case.case_id not in self.rows:
            raise KeyError(f"{case.case_id} not in {self.path.name}")
        return self.rows[case.case_id]

    @staticmethod
    def _float(row: dict, key: str) -> float | None:
        v = row.get(key, "")
        return float(v) if v not in ("", None) else None

    def predict(self, case: CaseInput):  # pragma: no cover - dispatched below
        raise NotImplementedError("use .malignancy or .biopsy")

    @property
    def malignancy(self) -> "_MalignancyView":
        return _MalignancyView(self)

    @property
    def biopsy(self) -> "_BiopsyView":
        return _BiopsyView(self)


class _MalignancyView:
    def __init__(self, src: PrecomputedModel):
        self.src, self.name = src, src.name

    def predict(self, case: CaseInput) -> MalignancyPrediction:
        row = self.src._row(case)
        if self.src._float(row, "p_malignant") is None:
            raise KeyError(f"{case.case_id}: no malignancy prediction in {self.src.path.name}")
        attrs = {k: v for k in ATTRIBUTE_NAMES if (v := self.src._float(row, f"attr_{k}")) is not None}
        return MalignancyPrediction(probability=float(row["p_malignant"]),
                                    threshold=self.src._float(row, "threshold") or 0.5,
                                    uncertainty=self.src._float(row, "uncertainty") or 0.0,
                                    attributes=attrs, saliency_path=row.get("saliency_path") or None,
                                    model_name=self.name)


class _BiopsyView:
    def __init__(self, src: PrecomputedModel):
        self.src, self.name = src, src.biopsy_name

    def predict(self, case: CaseInput) -> VirtualBiopsyPrediction:
        row = self.src._row(case)
        sub = {s: v for s in SUBTYPES if (v := self.src._float(row, f"sub_{s}")) is not None}
        bio = {b: v for b in BIOMARKERS if (v := self.src._float(row, f"bio_{b}")) is not None}
        if not sub and not bio:
            raise ValueError(f"{self.src.path.name} has no virtual-biopsy columns")
        return VirtualBiopsyPrediction(subtype_probs=sub, biomarker_probs=bio, model_name=self.name)
