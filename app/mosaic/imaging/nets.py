"""3D networks for nodule patches (input: 1 x 48^3 centre/random crop of the 64^3 patch, values in [0, 1]).

* ``SmallCNN3D`` and ``MultiTaskResNet10`` are the Stage 2 models, unchanged, so the checkpoints trained in
  ``Final_AML_S2_EDA_baseline.ipynb`` load with ``load_state_dict``.
* ``ViT3D`` and ``DeformableViT3D`` are the Stage 3 transformer encoders. They share the same convolutional
  stem, token grid (8^3), width and depth; the only difference is the attention:

  - ``ViT3D``: global multi-head self-attention between all 512 tokens [dosovitskiy2021vit];
  - ``DeformableViT3D``: deformable attention in the style of DAT [xia2022dat], adapted to 3D. Keys and values
    are not taken from all tokens but sampled (trilinear ``grid_sample``) at a small set of points whose
    positions are predicted from the queries, so the model can move its attention towards the nodule border
    (spiculation, lobulation) and away from the surrounding parenchyma. 512 queries attend to 64 sampled
    points, so the attention is 8x cheaper than in ``ViT3D``.

  The convolutional stem follows the observation that early convolutions make transformers easier to train
  on small datasets; with about 450 labelled nodules this matters more than the patch-embedding details.

* ResNet-10 variants for the multi-task comparison (same encoder, only the part after it changes):
  heavier MLP heads, heads that also see earlier stages (multi-scale), two columns exchanging features through
  cross-stitch units [misra2016crossstitch] and the MedicalNet initialisation (Med3D [chen2019med3d], weights
  shipped with MONAI). The plain MONAI ``resnet10`` used in Stage 2 is *not* pretrained: ``pretrained=False``
  is its default, so it was trained from scratch.

Every encoder exposes ``cam_layer``: a module whose output is a 5D feature map (B, C, D, H, W), used for
Grad-CAM (``gradcam.grad_cam``). For the transformers it is the token grid of the last block.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

N_ATTR, N_SUB, N_BIO = 8, 3, 3


# --------------------------------------------------------------------------------------------- Stage 2 models
class SmallCNN3D(nn.Module):
    """Stage 2 baseline (best malignancy model, test AUC 0.922). Single logit output."""

    def __init__(self, channels=(16, 32, 64, 128), dropout=0.3):
        super().__init__()
        layers, c_in = [], 1
        for c_out in channels:
            layers += [nn.Conv3d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm3d(c_out), nn.ReLU(inplace=True),
                       nn.Conv3d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm3d(c_out), nn.ReLU(inplace=True),
                       nn.MaxPool3d(2)]
            c_in = c_out
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool3d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(c_in, 1))

    def forward(self, x):
        return self.head(self.features(x))

    @property
    def cam_layer(self) -> nn.Module:
        return self.features[-2]          # last ReLU, before the final max-pool (as in Stage 2)


def make_head(feat_dim: int, out: int, kind: str = "linear", hidden: int = 256, dropout: float = 0.3) -> nn.Module:
    """``linear`` (Stage 2) or ``mlp``: one hidden layer, a non-linear head per task on the shared features."""
    if kind == "linear":
        return nn.Linear(feat_dim, out)
    if kind == "mlp":
        return nn.Sequential(nn.Linear(feat_dim, hidden), nn.ReLU(inplace=True), nn.Dropout(dropout),
                             nn.Linear(hidden, out))
    raise ValueError(f"unknown head type {kind!r}")


class MultiTaskHeads(nn.Module):
    """Shared encoder + the four Stage 2 heads. Attribute names match ``MultiTaskResNet10`` of Stage 2, so the
    same loss, training loop and checkpoint format work for every encoder."""

    def __init__(self, encoder: nn.Module, feat_dim: int, dropout: float = 0.3, head: str = "linear",
                 hidden: int = 256):
        super().__init__()
        self.encoder = encoder
        self.drop = nn.Dropout(dropout)
        self.head_mal = make_head(feat_dim, 1, head, hidden, dropout)
        self.head_attr = make_head(feat_dim, N_ATTR, head, hidden, dropout)
        self.head_sub = make_head(feat_dim, N_SUB, head, hidden, dropout)
        self.head_bio = make_head(feat_dim, N_BIO, head, hidden, dropout)
        self.log_vars = nn.Parameter(torch.zeros(4))  # homoscedastic task uncertainty (mal, attr, sub, bio)

    def forward(self, x):
        h = self.drop(self.encoder(x))
        return {"mal": self.head_mal(h).squeeze(1), "attr": torch.sigmoid(self.head_attr(h)),
                "sub": self.head_sub(h), "bio": self.head_bio(h)}

    @property
    def cam_layer(self) -> nn.Module:
        return self.encoder.cam_layer if hasattr(self.encoder, "cam_layer") else self.encoder.layer4


class MultiTaskResNet10(MultiTaskHeads):
    """Stage 2 multi-task model (MONAI ResNet-10 encoder, 512-d features). Needs ``monai``."""

    def __init__(self, dropout: float = 0.3):
        from monai.networks.nets import resnet10
        super().__init__(resnet10(spatial_dims=3, n_input_channels=1, feed_forward=False), 512, dropout)


class MalignancyView(nn.Module):
    """Exposes only the malignancy logit of a multi-task model, shape (B, 1) like the single-task models."""

    def __init__(self, net: MultiTaskHeads):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x)["mal"].unsqueeze(1)

    @property
    def cam_layer(self) -> nn.Module:
        return self.net.cam_layer


# ----------------------------------------------------------------------------------------------- transformers
class ConvStem(nn.Module):
    """48^3 -> dim x 8^3 tokens: two 3x3x3 conv layers (the second with stride 2), then a 3x3x3 / stride 3
    projection."""

    def __init__(self, dim: int, width: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(1, width, 3, padding=1, bias=False), nn.BatchNorm3d(width), nn.GELU(),
            nn.Conv3d(width, 2 * width, 3, stride=2, padding=1, bias=False), nn.BatchNorm3d(2 * width), nn.GELU(),
            nn.Conv3d(2 * width, dim, 3, stride=3),
        )

    def forward(self, x):
        return self.net(x)


class MLP(nn.Module):
    def __init__(self, dim: int, ratio: float = 4.0, drop: float = 0.0):
        super().__init__()
        hidden = int(dim * ratio)
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(drop), nn.Linear(hidden, dim),
                                 nn.Dropout(drop))

    def forward(self, x):
        return self.net(x)


class DropPath(nn.Module):
    """Stochastic depth: drops the whole residual branch of a sample with probability p during training."""

    def __init__(self, p: float = 0.0):
        super().__init__()
        self.p = p

    def forward(self, x):
        if not self.training or self.p == 0.0:
            return x
        keep = x.new_empty(x.shape[0], *([1] * (x.ndim - 1))).bernoulli_(1 - self.p)
        return x * keep / (1 - self.p)


class GlobalAttention(nn.Module):
    """Standard multi-head self-attention between all tokens."""

    def __init__(self, dim: int, heads: int, attn_drop: float = 0.0):
        super().__init__()
        self.heads, self.attn_drop = heads, attn_drop
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, grid):
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop if self.training else 0.0)
        return self.proj(out.transpose(1, 2).reshape(b, n, c))


class DeformableAttention3D(nn.Module):
    """3D deformable multi-head attention (DAT, Xia et al. 2022, adapted from 2D).

    1. Reference points: a uniform ``points^3`` grid over the token volume.
    2. An offset network (depthwise conv, GELU, 1x1 conv) predicts a 3D offset for each reference point from
       the queries, separately for each of ``groups`` channel groups. Offsets are bounded with tanh to
       ``offset_range`` reference-cell sizes.
    3. Keys and values are computed from the token features sampled at the shifted points with trilinear
       interpolation, so the operation stays differentiable with respect to the positions.
    4. All queries attend to the sampled keys (multi-head scaled dot-product attention).

    ``last_points`` keeps the sampled positions of the last forward pass (normalised coordinates in [-1, 1],
    order x=W, y=H, z=D as in ``grid_sample``), for visualising where the model looks."""

    def __init__(self, dim: int, heads: int, grid: int = 8, points: int = 4, groups: int = 4,
                 offset_range: float = 2.0, attn_drop: float = 0.0):
        super().__init__()
        assert dim % heads == 0 and dim % groups == 0 and grid % points == 0
        self.dim, self.heads, self.groups, self.points = dim, heads, groups, points
        self.attn_drop, self.offset_range = attn_drop, offset_range
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, 2 * dim)
        self.proj = nn.Linear(dim, dim)
        gdim, stride = dim // groups, grid // points
        k = stride + 1 if stride > 1 else 3          # kernel covers one reference cell plus its border
        self.offset_net = nn.Sequential(
            nn.Conv3d(gdim, gdim, k, stride=stride, padding=k // 2, groups=gdim), nn.GELU(),
            nn.Conv3d(gdim, 3, 1, bias=False))
        nn.init.zeros_(self.offset_net[-1].weight)   # start from the uniform grid
        centres = torch.linspace(-1 + 1 / points, 1 - 1 / points, points)
        zz, yy, xx = torch.meshgrid(centres, centres, centres, indexing="ij")
        self.register_buffer("reference", torch.stack((xx, yy, zz), dim=-1), persistent=False)  # (P, P, P, 3)
        self.last_points: torch.Tensor | None = None

    def forward(self, x, grid):
        b, n, c = x.shape
        d, h, w = grid
        g, gdim, p = self.groups, c // self.groups, self.points
        q = self.q(x)
        q_map = q.transpose(1, 2).reshape(b * g, gdim, d, h, w)
        offsets = self.offset_net(q_map)                                   # (B*G, 3, P', P', P')
        if offsets.shape[2:] != (p, p, p):
            offsets = F.adaptive_avg_pool3d(offsets, p)
        offsets = torch.tanh(offsets).permute(0, 2, 3, 4, 1) * (self.offset_range * 2 / p)
        pos = (self.reference.unsqueeze(0) + offsets).clamp(-1, 1)          # (B*G, P, P, P, 3)
        self.last_points = pos.detach().reshape(b, g, p ** 3, 3)

        x_map = x.transpose(1, 2).reshape(b * g, gdim, d, h, w)
        sampled = F.grid_sample(x_map, pos, mode="bilinear", padding_mode="border", align_corners=True)
        sampled = sampled.reshape(b, c, p ** 3).transpose(1, 2)            # (B, M, C), M = P^3
        k, v = self.kv(sampled).chunk(2, dim=-1)
        hd = c // self.heads
        q = q.reshape(b, n, self.heads, hd).transpose(1, 2)
        k = k.reshape(b, -1, self.heads, hd).transpose(1, 2)
        v = v.reshape(b, -1, self.heads, hd).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop if self.training else 0.0)
        return self.proj(out.transpose(1, 2).reshape(b, n, c))


class Block(nn.Module):
    def __init__(self, dim: int, attn: nn.Module, mlp_ratio: float = 4.0, drop: float = 0.0, drop_path: float = 0.0):
        super().__init__()
        self.norm1, self.attn = nn.LayerNorm(dim), attn
        self.norm2, self.mlp = nn.LayerNorm(dim), MLP(dim, mlp_ratio, drop)
        self.drop_path = DropPath(drop_path)

    def forward(self, x, grid):
        x = x + self.drop_path(self.attn(self.norm1(x), grid))
        return x + self.drop_path(self.mlp(self.norm2(x)))


class _TokenMap(nn.Identity):
    """Identity on the (B, C, D, H, W) token grid of the last block; Grad-CAM hooks here."""


class TransformerEncoder3D(nn.Module):
    """Conv stem -> learned position embedding -> ``depth`` blocks -> mean of the tokens (``dim`` features)."""

    def __init__(self, attention: str = "global", dim: int = 192, depth: int = 4, heads: int = 4,
                 crop: int = 48, drop: float = 0.1, drop_path: float = 0.1, points: int = 4, groups: int = 4):
        super().__init__()
        self.stem = ConvStem(dim)
        with torch.no_grad():
            self.grid = tuple(self.stem(torch.zeros(1, 1, crop, crop, crop)).shape[2:])
        n_tokens = math.prod(self.grid)
        self.pos = nn.Parameter(torch.zeros(1, n_tokens, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.pos_drop = nn.Dropout(drop)
        rates = torch.linspace(0, drop_path, depth).tolist()

        def make_attn():
            if attention == "global":
                return GlobalAttention(dim, heads)
            if attention == "deformable":
                return DeformableAttention3D(dim, heads, grid=self.grid[0], points=points, groups=groups)
            raise ValueError(f"unknown attention {attention!r}")

        self.blocks = nn.ModuleList(Block(dim, make_attn(), drop=drop, drop_path=r) for r in rates)
        self.norm = nn.LayerNorm(dim)
        self.token_map = _TokenMap()
        self.out_dim = dim
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x):
        t = self.stem(x)                                   # (B, C, D, H, W)
        b, c = t.shape[:2]
        t = self.pos_drop(t.flatten(2).transpose(1, 2) + self.pos)
        for blk in self.blocks:
            t = blk(t, self.grid)
        t = self.norm(t)
        fmap = self.token_map(t.transpose(1, 2).reshape(b, c, *self.grid))
        return fmap.mean(dim=(2, 3, 4))

    @property
    def cam_layer(self) -> nn.Module:
        return self.token_map


class SingleTask(nn.Module):
    """Encoder + dropout + linear malignancy head, output (B, 1) like ``SmallCNN3D``."""

    def __init__(self, encoder: nn.Module, feat_dim: int, dropout: float = 0.3):
        super().__init__()
        self.encoder, self.drop, self.head = encoder, nn.Dropout(dropout), nn.Linear(feat_dim, 1)

    def forward(self, x):
        return self.head(self.drop(self.encoder(x)))

    @property
    def cam_layer(self) -> nn.Module:
        return self.encoder.cam_layer if hasattr(self.encoder, "cam_layer") else self.encoder.layer4


def ViT3D(**kw) -> TransformerEncoder3D:
    return TransformerEncoder3D(attention="global", **kw)


def DeformableViT3D(**kw) -> TransformerEncoder3D:
    return TransformerEncoder3D(attention="deformable", **kw)


def _resnet10_encoder():
    from monai.networks.nets import resnet10
    return resnet10(spatial_dims=3, n_input_channels=1, feed_forward=False)


# ------------------------------------------------------------------------- ResNet-10 multi-task variants
RESNET_STAGES = ("layer1", "layer2", "layer3", "layer4")
RESNET_WIDTHS = {"layer1": 64, "layer2": 128, "layer3": 256, "layer4": 512}


def _resnet_stem(net: nn.Module, x: torch.Tensor) -> torch.Tensor:
    x = net.act(net.bn1(net.conv1(x)))
    return x if getattr(net, "no_max_pool", False) else net.maxpool(x)


def medicalnet_resnet10(load_weights: bool = True) -> nn.Module:
    """MONAI ResNet-10 with the MedicalNet (Med3D) weights, pre-trained on 23 medical CT/MR segmentation datasets.
    The weights need ``shortcut_type="B"`` and no bias in the downsampling convolutions; they are downloaded
    from the Hugging Face Hub (``huggingface_hub``) the first time. ``load_weights=False`` only builds the
    network, e.g. before loading a fine-tuned checkpoint."""
    from monai.networks.nets import resnet10
    net = resnet10(spatial_dims=3, n_input_channels=1, feed_forward=False, shortcut_type="B", bias_downsample=False)
    if load_weights:
        from monai.networks.nets.resnet import get_pretrained_resnet_medicalnet
        state = {k.replace("module.", ""): v for k, v in get_pretrained_resnet_medicalnet(10, datasets23=True).items()}
        own = net.state_dict()
        loaded = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
        missing = [k for k in own if k not in loaded and not k.endswith("num_batches_tracked")]
        if missing:
            raise RuntimeError(f"MedicalNet weights do not cover {len(missing)} tensors, e.g. {missing[:3]}")
        net.load_state_dict(loaded, strict=False)
    return net


class ResNetFeatures(nn.Module):
    """Runs a MONAI ResNet stage by stage and returns the global-average-pooled output of ``stages``,
    concatenated. ``stages=("layer2", "layer3", "layer4")`` lets the heads use earlier, less task-specific
    features as well as the last stage (896 features instead of 512)."""

    def __init__(self, net: nn.Module, stages=("layer2", "layer3", "layer4")):
        super().__init__()
        self.net, self.stages = net, tuple(stages)
        self.feat_dim = sum(RESNET_WIDTHS[s] for s in self.stages)
        self.cam_out = _TokenMap()

    def forward(self, x):
        x, feats = _resnet_stem(self.net, x), []
        for name in RESNET_STAGES:
            x = getattr(self.net, name)(x)
            if name == "layer4":
                x = self.cam_out(x)
            if name in self.stages:
                feats.append(x.mean(dim=(2, 3, 4)))
        return torch.cat(feats, dim=1)

    @property
    def cam_layer(self) -> nn.Module:
        return self.cam_out


class CrossStitch(nn.Module):
    """Learned per-channel linear mix of two feature maps [misra2016crossstitch]:
    (a', b') = (w_aa a + w_ab b, w_ba a + w_bb b), initialised close to the identity (0.9 / 0.1)."""

    def __init__(self, channels: int, keep: float = 0.9):
        super().__init__()
        init = torch.tensor([[keep, 1 - keep], [1 - keep, keep]])
        self.alpha = nn.Parameter(init[:, :, None].repeat(1, 1, channels))     # (2, 2, C)

    def forward(self, a, b):
        w = self.alpha[..., None, None, None]                                   # (2, 2, C, 1, 1, 1)
        return w[0, 0] * a + w[0, 1] * b, w[1, 0] * a + w[1, 1] * b


class CrossStitchResNet10(nn.Module):
    """Two ResNet-10 columns that exchange features after every stage through cross-stitch units: column 0
    serves the LIDC tasks (malignancy, attributes), column 1 the NSCLC tasks (subtype, biomarkers). Each task
    group gets its own encoder, but the network learns how much the groups share ("cross-talk"), instead of
    sharing everything (Stage 2) or nothing. Same outputs and attribute names as ``MultiTaskHeads``."""

    def __init__(self, dropout: float = 0.3):
        super().__init__()
        self.cols = nn.ModuleList([_resnet10_encoder(), _resnet10_encoder()])
        self.stitch = nn.ModuleList([CrossStitch(RESNET_WIDTHS[s]) for s in RESNET_STAGES])
        self.cam_out = _TokenMap()
        self.drop = nn.Dropout(dropout)
        self.head_mal, self.head_attr = nn.Linear(512, 1), nn.Linear(512, N_ATTR)
        self.head_sub, self.head_bio = nn.Linear(512, N_SUB), nn.Linear(512, N_BIO)
        self.log_vars = nn.Parameter(torch.zeros(4))

    def forward(self, x):
        a, b = _resnet_stem(self.cols[0], x), _resnet_stem(self.cols[1], x)
        for k, name in enumerate(RESNET_STAGES):
            a, b = getattr(self.cols[0], name)(a), getattr(self.cols[1], name)(b)
            a, b = self.stitch[k](a, b)
        a = self.cam_out(a)
        ha, hb = self.drop(a.mean(dim=(2, 3, 4))), self.drop(b.mean(dim=(2, 3, 4)))
        return {"mal": self.head_mal(ha).squeeze(1), "attr": torch.sigmoid(self.head_attr(ha)),
                "sub": self.head_sub(hb), "bio": self.head_bio(hb)}

    @property
    def cam_layer(self) -> nn.Module:
        return self.cam_out

    def stitch_weights(self) -> dict:
        """Mean share of the *other* column in each stage, for each column (0 = no exchange)."""
        return {s: [float(u.alpha[0, 1].mean()), float(u.alpha[1, 0].mean())]
                for s, u in zip(RESNET_STAGES, self.stitch)}


# name -> (single-task builder, multi-task builder). Names are what the experiments and model cards use.
# Each builder takes ``pretrained``: whether to load pre-trained weights (only the MedicalNet variant has any);
# it is False when a fine-tuned checkpoint is loaded afterwards.
ARCHITECTURES = {
    "Small 3D CNN": (lambda pretrained: SmallCNN3D(), None),
    "ResNet-10 3D": (lambda pretrained: SingleTask(_resnet10_encoder(), 512), lambda pretrained: MultiTaskResNet10()),
    "ViT 3D": (lambda pretrained: SingleTask(ViT3D(), 192), lambda pretrained: MultiTaskHeads(ViT3D(), 192)),
    "Deformable ViT 3D": (lambda pretrained: SingleTask(DeformableViT3D(), 192),
                          lambda pretrained: MultiTaskHeads(DeformableViT3D(), 192)),
    # ResNet-10 multi-task variants (the encoder is the Stage 2 one; only what follows it changes)
    "ResNet-10 3D, MLP heads": (None, lambda pretrained: MultiTaskHeads(_resnet10_encoder(), 512, head="mlp")),
    "ResNet-10 3D, multi-scale heads": (None, lambda pretrained: MultiTaskHeads(
        ResNetFeatures(_resnet10_encoder()), sum(RESNET_WIDTHS[s] for s in ("layer2", "layer3", "layer4")))),
    "ResNet-10 3D, cross-stitch": (None, lambda pretrained: CrossStitchResNet10()),
    "ResNet-10 3D, MedicalNet init": (lambda pretrained: SingleTask(medicalnet_resnet10(pretrained), 512),
                                      lambda pretrained: MultiTaskHeads(medicalnet_resnet10(pretrained), 512)),
}


def build(name: str, multitask: bool = False, pretrained: bool = True) -> nn.Module:
    single, multi = ARCHITECTURES[name]
    builder = multi if multitask else single
    if builder is None:
        raise ValueError(f"{name} has no {'multi' if multitask else 'single'}-task variant")
    return builder(pretrained)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
