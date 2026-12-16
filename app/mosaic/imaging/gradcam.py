"""Grad-CAM saliency maps [selvaraju2017gradcam] for the 3D models (any model exposing ``cam_layer``) and, for
the deformable transformer, the positions its attention sampled. The maps are what the report attaches to a
prediction; they show where the evidence was taken from, not why (see the limitations in the report)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def grad_cam(model: nn.Module, x: torch.Tensor, sign: float = 1.0, layer: nn.Module | None = None) -> np.ndarray:
    """Grad-CAM of the malignancy logit (``sign=-1`` for the benign evidence), upsampled to the input size and
    scaled to [0, 1]. ``x``: (B, 1, D, H, W). Works for single-task models (B, 1) and ``MalignancyView``."""
    layer = layer or model.cam_layer
    store = {}

    def hook(_, __, output):
        store["act"] = output
        output.register_hook(lambda g: store.__setitem__("grad", g))

    handle = layer.register_forward_hook(hook)
    model.eval()
    model.zero_grad()
    try:
        with torch.enable_grad():
            out = model(x)
            out = out["mal"] if isinstance(out, dict) else out
            (sign * out).sum().backward()
    finally:
        handle.remove()
    weights = store["grad"].mean(dim=(2, 3, 4), keepdim=True)
    cam = F.relu((weights * store["act"]).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[2:], mode="trilinear", align_corners=False)
    return (cam / (cam.amax(dim=(2, 3, 4), keepdim=True) + 1e-8)).detach().cpu().numpy()[:, 0]


def deformable_points(model: nn.Module, x: torch.Tensor) -> np.ndarray | None:
    """Sampled key positions of the last deformable block, in voxel coordinates (z, y, x) of the input crop:
    array (groups * points^3, 3), or None if the model has no deformable attention."""
    from .nets import DeformableAttention3D
    blocks = [m for m in model.modules() if isinstance(m, DeformableAttention3D)]
    if not blocks:
        return None
    model.eval()
    with torch.no_grad():
        model(x[:1])
    pts = blocks[-1].last_points[0].reshape(-1, 3).cpu().numpy()          # normalised (x, y, z) in [-1, 1]
    size = np.array(x.shape[2:][::-1], dtype=np.float32)                   # (W, H, D)
    return ((pts + 1) / 2 * (size - 1))[:, ::-1]                           # -> (z, y, x) voxels


def save_overlay(patch: np.ndarray, cam: np.ndarray, path: str | Path, title: str = "",
                 points: np.ndarray | None = None) -> str:
    """Central axial slice with the Grad-CAM overlay (and the deformable sampling points within +-6 slices,
    i.e. half a reference cell)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c = patch.shape[0] // 2
    fig, axes = plt.subplots(1, 2, figsize=(4.4, 2.4))
    for ax in axes:
        ax.imshow(patch[c], cmap="gray", vmin=0, vmax=1)
        ax.axis("off")
    axes[1].imshow(cam[c], cmap="jet", alpha=0.4)
    if points is not None:
        near = np.abs(points[:, 0] - c) <= 6
        axes[1].scatter(points[near, 2], points[near, 1], s=6, c="white", marker="x", linewidths=0.6)
    fig.suptitle(title, fontsize=7)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return str(path)
