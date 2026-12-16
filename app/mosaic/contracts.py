"""Shared data contracts of Mosaic of Evidence.

The three parts of the system meet only through the types defined here:

* imaging models (``MalignancyModel``, ``VirtualBiopsyModel``)  -> ``mosaic.imaging``
* evidence retrieval (``Retriever``)                            -> ``mosaic.rag``
* clinical reasoning (``Reasoner``)                             -> ``mosaic.reasoning``

The agents and the orchestrator (``mosaic.agents``, ``mosaic.orchestrator``) depend only on these
protocols, so any implementation can be swapped in without touching the orchestration code.
The core package uses only the Python standard library.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Protocol, runtime_checkable

ATTRIBUTE_NAMES = (
    "subtlety", "internalStructure", "calcification", "sphericity",
    "margin", "lobulation", "spiculation", "texture",
)
SUBTYPES = ("adenocarcinoma", "squamous", "other / NOS")
BIOMARKERS = ("EGFR", "KRAS", "ALK")
RISK_BANDS = ("low", "intermediate", "high")


@dataclass
class CaseInput:
    """One nodule to analyse: the 3D patch plus optional clinical data."""

    case_id: str
    patient_id: str
    patch_path: str | None = None          # .npz with key "patch": 64^3 voxels, 1 mm, lung window in [0, 1]
    dataset: str = "unknown"
    nodule_idx: int = 0
    clinical: dict[str, Any] = field(default_factory=dict)   # z in the report: age, sex, smoking history
    metadata: dict[str, Any] = field(default_factory=dict)   # anything else (spacing, reader attributes, ...)


@dataclass
class MalignancyPrediction:
    probability: float                      # P(malignant)
    threshold: float                        # decision threshold chosen on the validation set (Youden's J)
    uncertainty: float                      # std of the stochastic forward passes (MC dropout / TTA)
    attributes: dict[str, float] = field(default_factory=dict)   # predicted semantic attributes (rating scale)
    saliency_path: str | None = None        # Grad-CAM / attention map saved to disk
    model_name: str = ""

    @property
    def predicted_malignant(self) -> bool:
        return self.probability >= self.threshold


@dataclass
class VirtualBiopsyPrediction:
    subtype_probs: dict[str, float]         # keys: SUBTYPES
    biomarker_probs: dict[str, float]       # keys: BIOMARKERS
    model_name: str = ""


@dataclass
class Evidence:
    """One retrieved passage. ``id`` is what a report cites."""

    id: str
    source: str                             # BibTeX key or document name
    title: str
    text: str
    score: float = 0.0
    url: str = ""


@dataclass
class Recommendation:
    text: str
    citations: list[str] = field(default_factory=list)   # Evidence ids


@dataclass
class ClinicalAssessment:
    summary: str
    risk_band: str                          # one of RISK_BANDS
    recommendations: list[Recommendation]
    caveats: list[str] = field(default_factory=list)
    needs_second_read: bool = False
    reasoner: str = ""


@runtime_checkable
class MalignancyModel(Protocol):
    name: str

    def predict(self, case: CaseInput) -> MalignancyPrediction: ...


@runtime_checkable
class VirtualBiopsyModel(Protocol):
    name: str

    def predict(self, case: CaseInput) -> VirtualBiopsyPrediction: ...


@runtime_checkable
class Retriever(Protocol):
    def retrieve(self, query: str, k: int = 5) -> list[Evidence]: ...


@runtime_checkable
class Reasoner(Protocol):
    name: str

    def assess(self, findings: dict[str, Any], retriever: Retriever,
               evidence: list[Evidence]) -> tuple[ClinicalAssessment, list[Evidence]]:
        """Return the assessment and every passage it was allowed to cite
        (the passages given in ``evidence`` plus any it retrieved itself)."""
        ...


def to_dict(obj: Any) -> Any:
    """dataclass -> plain JSON-serialisable structure."""
    if hasattr(obj, "__dataclass_fields__"):
        return asdict(obj)
    if isinstance(obj, (list, tuple)):
        return [to_dict(o) for o in obj]
    if isinstance(obj, dict):
        return {k: to_dict(v) for k, v in obj.items()}
    return obj
