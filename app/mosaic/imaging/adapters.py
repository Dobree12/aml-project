"""PyTorch models behind the ``MalignancyModel`` / ``VirtualBiopsyModel`` contracts (``--weights`` in the CLI).

Two checkpoint formats are accepted:

* Stage 3 (``train.cross_validate``): the k fold models of one architecture. Their predictions are averaged
  (ensemble) over the folds and over Monte Carlo dropout passes; the spread is the reported uncertainty and the
  threshold is the mean of the fold thresholds.
* Stage 2 (``Final_AML_S2_EDA_baseline.ipynb``): a plain ``state_dict`` of the Small 3D CNN, the ResNet-10 or the
  multi-task ResNet-10. The architecture is recognised from the parameter names, and the model name matches
  the Stage 2 model cards.

Inference runs on the CPU unless a GPU is available; one patch with 20 dropout passes takes about a second.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ..contracts import (ATTRIBUTE_NAMES, BIOMARKERS, SUBTYPES, CaseInput, MalignancyPrediction,
                         VirtualBiopsyPrediction)
from . import nets
from .data import CROP, crop_and_augment, denormalise_attributes

STAGE2_NAMES = {"small_cnn": "Small 3D CNN (Stage 2)", "resnet10": "ResNet-10 3D (Stage 2)",
                "multitask": "Multi-task ResNet-10 3D (Stage 2)"}


def _stage2_model(state: dict) -> tuple[nn.Module, bool, str]:
    keys = set(state)
    if any(k.startswith("features.") for k in keys):
        return nets.SmallCNN3D(), False, STAGE2_NAMES["small_cnn"]
    if "head_mal.weight" in keys:
        return nets.MultiTaskResNet10(), True, STAGE2_NAMES["multitask"]
    if "conv1.weight" in keys and "fc.weight" in keys:
        from monai.networks.nets import resnet10
        return resnet10(spatial_dims=3, n_input_channels=1, num_classes=1), False, STAGE2_NAMES["resnet10"]
    raise ValueError("unrecognised checkpoint: not a Stage 2 state_dict nor a Stage 3 CV checkpoint")


class _ResNetCam(nn.Module):
    """Gives the plain MONAI ResNet-10 of Stage 2 the ``cam_layer`` attribute."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x)

    @property
    def cam_layer(self):
        return self.net.layer4


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu"):
    """-> (list of models in eval mode, multitask flag, model name, thresholds or None)."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    if isinstance(ckpt, dict) and ckpt.get("format", "").startswith("mosaic-cv-ensemble"):
        models = []
        for state in ckpt["states"]:
            m = nets.build(ckpt["arch"], ckpt["multitask"], pretrained=False)
            m.load_state_dict(state)
            m.mosaic_tasks = tuple(ckpt.get("tasks") or (("mal", "attr", "sub", "bio") if ckpt["multitask"] else ("mal",)))
            models.append(m.to(device).eval())
        return models, ckpt["multitask"], ckpt["model_name"], list(ckpt["thresholds"])
    model, multitask, name = _stage2_model(ckpt)
    model.load_state_dict(ckpt)
    if name == STAGE2_NAMES["resnet10"]:
        model = _ResNetCam(model)
    return [model.to(device).eval()], multitask, name, None


def load_patch(case: CaseInput, crop: int = CROP) -> torch.Tensor:
    if not case.patch_path or not Path(case.patch_path).exists():
        raise FileNotFoundError(f"{case.case_id}: patch file not available ({case.patch_path}); "
                                "set MOSAIC_DATA_DIR to the folder with the patches")
    patch = np.load(case.patch_path)["patch"].astype(np.float32)
    return torch.from_numpy(crop_and_augment(patch, augment=False, crop=crop))[None, None]


class _TorchModel:
    def __init__(self, weights: str | Path, mc_samples: int = 20, device: str | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.models, self.multitask, self.name, self.thresholds = load_checkpoint(weights, self.device)
        self.tasks = getattr(self.models[0], "mosaic_tasks",
                             ("mal", "attr", "sub", "bio") if self.multitask else ("mal",))
        self.mc_samples = mc_samples

    @torch.no_grad()
    def _draws(self, x: torch.Tensor) -> list[dict]:
        per_model = max(self.mc_samples // len(self.models), 1)
        draws = []
        for m in self.models:
            m.eval()
            for mod in m.modules():
                if isinstance(mod, nn.Dropout) and per_model > 1:
                    mod.train()
            for _ in range(per_model):
                out = m(x)
                if isinstance(out, dict):
                    draws.append({"mal": torch.sigmoid(out["mal"])[0].item(), "attr": out["attr"][0].cpu().numpy(),
                                  "sub": torch.softmax(out["sub"], 1)[0].cpu().numpy(),
                                  "bio": torch.sigmoid(out["bio"])[0].cpu().numpy()})
                else:
                    draws.append({"mal": torch.sigmoid(out.reshape(-1))[0].item()})
            m.eval()
        return draws


class TorchMalignancyModel(_TorchModel):
    """``threshold`` is used only for Stage 2 checkpoints; Stage 3 checkpoints carry their own."""

    def __init__(self, weights, threshold: float = 0.5, mc_samples: int = 20, device=None,
                 saliency_dir: str | Path | None = None):
        super().__init__(weights, mc_samples, device)
        if "mal" not in self.tasks:
            raise ValueError(f"{self.name} was not trained on malignancy (tasks: {', '.join(self.tasks)})")
        self.threshold = float(np.mean(self.thresholds)) if self.thresholds else threshold
        self.saliency_dir = Path(saliency_dir) if saliency_dir else None

    def predict(self, case: CaseInput) -> MalignancyPrediction:
        x = load_patch(case).to(self.device)
        draws = self._draws(x)
        p = np.array([d["mal"] for d in draws])
        attrs = {}
        if self.multitask and "attr" in self.tasks:
            mean_attr = denormalise_attributes(np.mean([d["attr"] for d in draws], axis=0))
            attrs = {a: round(float(v), 2) for a, v in zip(ATTRIBUTE_NAMES, mean_attr)}
        saliency = self._saliency(case, x, float(p.mean())) if self.saliency_dir else None
        return MalignancyPrediction(probability=round(float(p.mean()), 4), threshold=round(self.threshold, 4),
                                    uncertainty=round(float(p.std()), 4), attributes=attrs,
                                    saliency_path=saliency, model_name=self.name)

    def _saliency(self, case: CaseInput, x: torch.Tensor, p: float) -> str:
        from .gradcam import deformable_points, grad_cam, save_overlay
        model = self.models[0]
        sign = 1.0 if p >= self.threshold else -1.0
        cam = grad_cam(model, x, sign)[0]
        pts = deformable_points(model, x)
        title = f"{case.case_id}  p={p:.2f}  evidence: {'malignant' if sign > 0 else 'benign'}"
        return save_overlay(x[0, 0].cpu().numpy(), cam, self.saliency_dir / f"{case.case_id}.png", title, pts)


class TorchVirtualBiopsyModel(_TorchModel):
    def __init__(self, weights, mc_samples: int = 20, device=None):
        super().__init__(weights, mc_samples, device)
        if not self.multitask or not {"sub", "bio"} <= set(self.tasks):
            raise ValueError(f"{self.name} has no trained subtype / biomarker heads")

    def predict(self, case: CaseInput) -> VirtualBiopsyPrediction:
        draws = self._draws(load_patch(case).to(self.device))
        sub = np.mean([d["sub"] for d in draws], axis=0)
        bio = np.mean([d["bio"] for d in draws], axis=0)
        return VirtualBiopsyPrediction(subtype_probs={s: round(float(v), 4) for s, v in zip(SUBTYPES, sub)},
                                       biomarker_probs={b: round(float(v), 4) for b, v in zip(BIOMARKERS, bio)},
                                       model_name=self.name)


def saliency_for_cases(weights: str | Path, oof, cache, out_dir: str | Path, device=None) -> dict[str, str]:
    """Grad-CAM overlay of every case in an out-of-fold table, computed with the fold model that predicted it
    (the ensemble's first model for fold -1). Returns case_id -> PNG path, for ``export_predictions``."""
    from .gradcam import deformable_points, grad_cam, save_overlay
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    models, _, name, _ = load_checkpoint(weights, device)
    paths = {}
    for row in oof.itertuples(index=False):
        model = models[max(int(getattr(row, "fold", 0)), 0) % len(models)]
        patch = crop_and_augment(cache.load(row.patch_rel_path).astype(np.float32), augment=False)
        x = torch.from_numpy(patch)[None, None].to(device)
        sign = 1.0 if row.p_malignant >= row.threshold else -1.0
        cam = grad_cam(model, x, sign)[0]
        title = f"{row.case_id}  p={row.p_malignant:.2f}  evidence: {'malignant' if sign > 0 else 'benign'}"
        paths[row.case_id] = save_overlay(patch, cam, Path(out_dir) / f"{row.case_id}.png", title,
                                          deformable_points(model, x))
    return paths
