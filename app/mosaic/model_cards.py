"""Model cards: the validated performance of every prediction head, and the policy that decides
whether the agents may use a head or must abstain.

The numbers come from the held-out test sets (Stage 2: report Tables 4.2 and 4.3). After a new
experiment, regenerate ``model_cards.json`` with ``ModelCards.from_results(...)`` or edit it by hand;
the agents read it at start-up, so a head that improves past the thresholds is used automatically.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

DEFAULT_PATH = Path(__file__).with_name("model_cards.json")

# Reliability policy (see report, Governance > Agency)
MIN_AUC = 0.70            # point estimate
MIN_POSITIVES = 10        # positives in the test set, below this the AUC is not interpretable
MIN_BALANCED_ACC = 0.60   # 3-class subtype task (chance = 0.33)
MIN_SUBTYPE_N = 30


@dataclass
class HeadCard:
    task: str                       # "malignancy", "subtype", "EGFR", ...
    model: str
    metric: str                     # "AUC" or "balanced_accuracy"
    value: float | None
    ci_low: float | None = None
    ci_high: float | None = None
    n_test: int = 0
    n_pos: int | None = None
    source: str = ""                # where the number comes from (report table, results file)

    def reliability(self) -> tuple[bool, str]:
        """(usable, reason). A head is usable only if its test performance is clearly above chance."""
        if self.value is None:
            return False, f"{self.task}: no test estimate available"
        if self.metric == "AUC":
            if self.n_pos is not None and self.n_pos < MIN_POSITIVES:
                return False, (f"{self.task}: only {self.n_pos} positive cases in the test set "
                               f"(minimum {MIN_POSITIVES}), the AUC is not interpretable")
            if self.ci_low is not None and self.ci_low <= 0.5:
                return False, (f"{self.task}: test AUC {self.value:.2f}, 95% CI "
                               f"[{self.ci_low:.2f}, {self.ci_high:.2f}] includes chance level")
            if self.value < MIN_AUC:
                return False, f"{self.task}: test AUC {self.value:.2f} below {MIN_AUC}"
            return True, f"{self.task}: test AUC {self.value:.2f}" + (
                f" [{self.ci_low:.2f}, {self.ci_high:.2f}]" if self.ci_low is not None else "")
        if self.metric == "balanced_accuracy":
            if self.n_test < MIN_SUBTYPE_N:
                return False, f"{self.task}: only {self.n_test} test cases (minimum {MIN_SUBTYPE_N})"
            if self.value < MIN_BALANCED_ACC:
                return False, f"{self.task}: balanced accuracy {self.value:.2f} below {MIN_BALANCED_ACC}"
            return True, f"{self.task}: balanced accuracy {self.value:.2f}"
        return False, f"{self.task}: unknown metric {self.metric}"


@dataclass
class ModelCards:
    heads: dict[str, HeadCard] = field(default_factory=dict)

    def get(self, task: str) -> HeadCard:
        return self.heads.get(task) or HeadCard(task=task, model="none", metric="AUC", value=None)

    @classmethod
    def load(cls, path: str | Path = DEFAULT_PATH) -> "ModelCards":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls({k: HeadCard(**v) for k, v in data["heads"].items()})

    def save(self, path: str | Path = DEFAULT_PATH) -> None:
        Path(path).write_text(json.dumps({"heads": {k: asdict(v) for k, v in self.heads.items()}},
                                         indent=2), encoding="utf-8")

    @classmethod
    def from_results(cls, malignancy: dict, aux: dict, malignancy_model: str,
                     multitask_model: str, source: str) -> "ModelCards":
        """Build the cards from the result dictionaries written by the training code
        (``test_results.json`` entry of the chosen model and ``multitask_aux_metrics.json``)."""
        heads = {"malignancy": HeadCard(
            task="malignancy", model=malignancy_model, metric="AUC", value=malignancy.get("AUC"),
            ci_low=malignancy.get("AUC_CI_low"), ci_high=malignancy.get("AUC_CI_high"),
            n_test=int(malignancy.get("TP", 0) + malignancy.get("FP", 0)
                       + malignancy.get("TN", 0) + malignancy.get("FN", 0)),
            n_pos=int(malignancy.get("TP", 0) + malignancy.get("FN", 0)) or None, source=source)}
        if "subtype_balanced_accuracy" in aux:
            heads["subtype"] = HeadCard(task="subtype", model=multitask_model, metric="balanced_accuracy",
                                        value=aux["subtype_balanced_accuracy"], n_test=aux.get("subtype_n", 0),
                                        source=source)
        for name in ("EGFR", "KRAS", "ALK"):
            e = aux.get(name, {})
            heads[name] = HeadCard(task=name, model=multitask_model, metric="AUC", value=e.get("AUC"),
                                   ci_low=e.get("AUC_CI_low"), ci_high=e.get("AUC_CI_high"),
                                   n_test=e.get("n_pos", 0) + e.get("n_neg", 0), n_pos=e.get("n_pos"),
                                   source=source)
        return cls(heads)
