"""Stage 3 experiments: patient-level k-fold cross-validation (CV) of the imaging models.

Why CV instead of the single Stage 2 split: the Stage 2 test set had 66 nodules (malignancy) and only 4 / 6 / 1
EGFR / KRAS / ALK positives, so the biomarker AUCs had confidence intervals spanning chance. With 5-fold CV every
case is predicted exactly once by a model that never saw its patient ("out-of-fold", OOF), so the pooled metrics
use all labelled cases (e.g. all ~39 EGFR-positive patients instead of 4).

Per fold k: the other folds are split again by patient into train / validation; the model is trained with early
stopping on the validation malignancy AUC (as in Stage 2), the decision threshold is chosen on the validation
set (Youden's J), and fold k is predicted with Monte Carlo dropout (mean probability and its standard deviation,
the uncertainty the agents use). Cases that are never used for training (e.g. LIDC nodules with a median rating
of 3 for the single-task model) are predicted by the ensemble of the fold models.

Task subsets (``tasks``): a multi-task network can be trained on some of its heads only, e.g. the 8 attributes
alone, so that the multi-task model is compared with single-task baselines of the *same* architecture. Without
the malignancy task, early stopping uses the validation loss of the trained tasks instead of the malignancy AUC.

Everything an experiment produces is written to ``out_dir``:
``cv_<model>.json`` (metrics, per-fold values, complexity, configuration), ``oof_<model>.csv`` (one row per case),
``history_<model>.csv`` and ``<model>.pt`` (the fold models, loaded by ``adapters.TorchMalignancyModel``).
``export_predictions`` writes the CSV read by the app (``--predictions``) and ``update_model_cards`` refreshes
the reliability cards the agents check before using a prediction head.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (balanced_accuracy_score, brier_score_loss, confusion_matrix, f1_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader

from ..model_cards import DEFAULT_PATH as CARDS_PATH, ModelCards
from . import nets
from .data import (ATTR_COLS, BIO_COLS, BIO_NAMES, CROP, LIDC, SUB_NAMES, PatchCache, PatchDataset,
                   denormalise_attributes)

ID_COLS = ["case_id", "patient_id", "dataset", "patch_rel_path", "malignancy_binary", "subtype_label",
           *BIO_COLS, *ATTR_COLS, "mask_mal", "mask_attr", "mask_sub", *[f"mask_{b}" for b in BIO_COLS]]


@dataclass
class Config:
    epochs: int = 60
    batch_size: int = 16
    lr: float = 3e-4
    weight_decay: float = 1e-4
    warmup_epochs: int = 0
    patience: int = 15
    folds: int = 5
    seed: int = 42
    mc_samples: int = 20          # Monte Carlo dropout passes at prediction time
    n_bootstrap: int = 1000
    num_workers: int = 2
    amp: bool = True


# Transformers trained from scratch: lower learning rate, stronger weight decay and a linear warm-up.
ARCH_OVERRIDES = {"ViT 3D": dict(lr=1e-4, weight_decay=0.05, warmup_epochs=5),
                  "Deformable ViT 3D": dict(lr=1e-4, weight_decay=0.05, warmup_epochs=5)}


def config_for(arch: str, **overrides) -> Config:
    return Config(**{**ARCH_OVERRIDES.get(arch, {}), **overrides})


TASKS = ("mal", "attr", "sub", "bio")
TASK_LABELS = {("mal",): "malignancy only", ("attr",): "attributes only", ("sub", "bio"): "subtype + biomarkers only",
               ("mal", "attr"): "malignancy + attributes"}


def normalise_tasks(tasks, multitask: bool) -> tuple:
    """Tasks in the canonical order; single-task models only have the malignancy task."""
    if not multitask:
        if tasks not in (None, ("mal",), ["mal"]):
            raise ValueError("single-task models only predict malignancy; use multitask=True for other tasks")
        return ("mal",)
    tasks = TASKS if tasks is None else tuple(t for t in TASKS if t in set(tasks))
    unknown = set(tasks) - set(TASKS)
    if not tasks or unknown:
        raise ValueError(f"tasks must be a non-empty subset of {TASKS}")
    return tasks


def model_name(arch: str, multitask: bool, tasks=None) -> str:
    tasks = normalise_tasks(tasks, multitask)
    if multitask and tasks != TASKS:
        return f"{arch} [{TASK_LABELS.get(tasks, ' + '.join(tasks))}] (Stage 3 CV)"
    return f"{'Multi-task ' if multitask else ''}{arch} (Stage 3 CV)"


def task_mask(df: pd.DataFrame, tasks) -> pd.Series:
    """Rows with a label for at least one of ``tasks``."""
    cols = {"mal": ["mask_mal"], "attr": ["mask_attr"], "sub": ["mask_sub"], "bio": [f"mask_{b}" for b in BIO_COLS]}
    return (df[[c for t in tasks for c in cols[t]]] == 1).any(axis=1)


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ------------------------------------------------------------------------------------------------- metrics
def youden_threshold(y, p) -> float:
    fpr, tpr, thr = roc_curve(y, p)
    return float(min(thr[np.argmax(tpr - fpr)], 1.0))


def expected_calibration_error(y, p, n_bins: int = 10) -> float:
    bins = np.linspace(0, 1, n_bins + 1)
    ids = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    return float(sum(abs(p[ids == b].mean() - y[ids == b].mean()) * (ids == b).mean()
                     for b in range(n_bins) if (ids == b).any()))


def bootstrap_auc_ci(y, p, n: int = 1000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) == 2:
            aucs.append(roc_auc_score(y[idx], p[idx]))
    return (float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))) if aucs else (math.nan, math.nan)


def evaluate_binary(y, p, threshold, n_bootstrap: int = 1000, seed: int = 42) -> dict:
    """Same metrics as Stage 2. ``threshold`` may be one value or one per case (each fold has its own)."""
    y, p = np.asarray(y, int), np.asarray(p, float)
    pred = (p >= np.asarray(threshold, float)).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    lo, hi = bootstrap_auc_ci(y, p, n_bootstrap, seed)
    return {"AUC": float(roc_auc_score(y, p)), "AUC_CI_low": lo, "AUC_CI_high": hi,
            "accuracy": float((tp + tn) / len(y)),
            "sensitivity": float(tp / (tp + fn)) if tp + fn else math.nan,
            "specificity": float(tn / (tn + fp)) if tn + fp else math.nan,
            "F1": float(f1_score(y, pred, zero_division=0)), "Brier": float(brier_score_loss(y, p)),
            "ECE": expected_calibration_error(y, p), "threshold": float(np.mean(threshold)),
            "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn)}


# ---------------------------------------------------------------------------------------------- training
def _masked_mean(values, mask):
    return (values * mask).sum() / mask.sum().clamp(min=1.0)


class Criterion:
    """Single-task: weighted BCE. Multi-task: the Stage 2 masked losses (Eq. 2.2) with homoscedastic
    uncertainty weighting [kendall2018multitask]; class weights are computed on the training fold."""

    def __init__(self, train_df: pd.DataFrame, multitask: bool, device, tasks=None):
        self.multitask = multitask
        self.tasks = normalise_tasks(tasks, multitask)
        mal = train_df.loc[train_df["mask_mal"] == 1, "malignancy_binary"]
        self.pw_mal = torch.tensor((mal == 0).sum() / max(mal.sum(), 1), device=device, dtype=torch.float32)
        if not multitask:
            return
        pw = []
        for b in BIO_COLS:
            labels = train_df.loc[train_df[f"mask_{b}"] == 1, b]
            pw.append(min((labels == 0).sum() / max(labels.sum(), 1), 20.0))   # capped: ALK has few positives
        self.pw_bio = torch.tensor(pw, dtype=torch.float32, device=device)
        counts = np.bincount(train_df.loc[train_df["mask_sub"] == 1, "subtype_label"].astype(int),
                             minlength=len(SUB_NAMES))
        self.sub_w = torch.tensor(counts.sum() / (len(SUB_NAMES) * np.maximum(counts, 1)), dtype=torch.float32,
                                  device=device)

    def per_task(self, out, batch) -> list:
        """(per-sample losses, mask) of each task in ``TASKS`` order."""
        m = batch["masks"]
        return [
            (F.binary_cross_entropy_with_logits(out["mal"], batch["mal"], pos_weight=self.pw_mal, reduction="none"),
             m[:, 0]),
            (F.smooth_l1_loss(out["attr"], batch["attr"], reduction="none").mean(dim=1), m[:, 1]),
            (F.cross_entropy(out["sub"], batch["sub"], weight=self.sub_w, reduction="none"), m[:, 2]),
            (F.binary_cross_entropy_with_logits(out["bio"], batch["bio"], pos_weight=self.pw_bio, reduction="none"),
             m[:, 3:]),
        ]

    def __call__(self, model, out, batch):
        if not self.multitask:
            return F.binary_cross_entropy_with_logits(out.squeeze(1), batch["mal"], pos_weight=self.pw_mal)
        total = 0.0
        for k, (values, mask) in enumerate(self.per_task(out, batch)):
            if TASKS[k] in self.tasks and mask.sum() > 0:
                total = total + torch.exp(-model.log_vars[k]) * _masked_mean(values, mask) + model.log_vars[k]
        return total


def _lr_lambda(cfg: Config):
    def f(epoch):
        if epoch < cfg.warmup_epochs:
            return (epoch + 1) / cfg.warmup_epochs
        t = (epoch - cfg.warmup_epochs) / max(cfg.epochs - cfg.warmup_epochs, 1)
        return 0.5 * (1 + math.cos(math.pi * t))
    return f


def _loader(frame, cache, cfg, augment, shuffle=False):
    return DataLoader(PatchDataset(frame, cache, augment=augment), batch_size=cfg.batch_size, shuffle=shuffle,
                      num_workers=cfg.num_workers, drop_last=shuffle and len(frame) % cfg.batch_size == 1)


def _forward_probs(model, x, multitask):
    out = model(x)
    if not multitask:
        return {"mal": torch.sigmoid(out.float().squeeze(1))}
    out = {k: v.float() for k, v in out.items()}
    return {"mal": torch.sigmoid(out["mal"]), "attr": out["attr"], "sub": torch.softmax(out["sub"], dim=1),
            "bio": torch.sigmoid(out["bio"])}


@torch.no_grad()
def predict(models, frame, cache, cfg: Config, multitask: bool, device, mc_samples: int = 1) -> dict:
    """Mean of the predicted probabilities over the models and ``mc_samples`` dropout passes, plus the standard
    deviation of P(malignant) (``mal_std``). Batch norm stays in evaluation mode; only dropout is sampled."""
    models = models if isinstance(models, (list, tuple)) else [models]
    for m in models:
        m.eval()
        if mc_samples > 1:
            for mod in m.modules():
                if isinstance(mod, nn.Dropout):
                    mod.train()
    chunks = []
    for batch in _loader(frame, cache, cfg, augment=False):
        x = batch["x"].to(device)
        draws = [_forward_probs(m, x, multitask) for m in models for _ in range(max(mc_samples, 1))]
        chunk = {k: torch.stack([d[k] for d in draws]).mean(0).cpu().numpy() for k in draws[0]}
        chunk["mal_std"] = torch.stack([d["mal"] for d in draws]).std(0, unbiased=False).cpu().numpy()
        chunks.append(chunk)
    for m in models:
        m.eval()
    return {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}


@torch.no_grad()
def validation_loss(model, frame, cache, cfg: Config, criterion: Criterion, device) -> float:
    """Mean over the trained tasks of their (unweighted) masked validation loss; lower is better."""
    model.eval()
    sums, counts = np.zeros(len(TASKS)), np.zeros(len(TASKS))
    for batch in _loader(frame, cache, cfg, augment=False):
        batch = {k: v.to(device) for k, v in batch.items()}
        out = {k: v.float() for k, v in model(batch["x"]).items()}
        for k, (values, mask) in enumerate(criterion.per_task(out, batch)):
            sums[k] += float((values * mask).sum())
            counts[k] += float(mask.sum())
    used = [k for k, t in enumerate(TASKS) if t in criterion.tasks and counts[k] > 0]
    return float(np.mean([sums[k] / counts[k] for k in used])) if used else math.nan


def fit(model, train_df, val_df, cache, cfg: Config, multitask: bool, device, tag: str = "", verbose=True,
        tasks=None):
    """Train with AdamW + (warm-up) cosine schedule; keep the weights with the best validation AUC (or, without
    the malignancy task, the lowest validation loss of the trained tasks)."""
    criterion = Criterion(train_df, multitask, device, tasks)
    by_auc = "mal" in criterion.tasks
    train_loader = _loader(train_df, cache, cfg, augment=True, shuffle=True)
    val_lab = val_df[val_df["mask_mal"] == 1] if by_auc else val_df
    y_val = val_lab["malignancy_binary"].astype(int).values if by_auc else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda(cfg))
    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    history, best_auc, best_state, bad = [], -math.inf, copy.deepcopy(model.state_dict()), 0
    t0 = time.time()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running, seen = 0.0, 0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            with torch.autocast(device_type=device.type, enabled=use_amp):
                out = model(batch["x"])
            out = {k: v.float() for k, v in out.items()} if multitask else out.float()
            loss = criterion(model, out, batch)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += loss.item() * len(batch["x"])
            seen += len(batch["x"])
        scheduler.step()
        entry = {"epoch": epoch, "train_loss": running / max(seen, 1), "lr": optimizer.param_groups[0]["lr"]}
        if by_auc:
            p_val = predict(model, val_lab, cache, cfg, multitask, device)["mal"]
            entry["val_auc"] = roc_auc_score(y_val, p_val) if len(np.unique(y_val)) == 2 else math.nan
            score, label = entry["val_auc"], f"val AUC {entry['val_auc']:.3f}"
        else:
            entry["val_loss"] = validation_loss(model, val_lab, cache, cfg, criterion, device)
            score, label = -entry["val_loss"], f"val loss {entry['val_loss']:.4f}"
        history.append(entry)
        if score > best_auc:
            best_auc, best_state, bad = score, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
        if verbose and (epoch == 1 or epoch % 10 == 0):
            print(f"[{tag}] epoch {epoch:3d}  loss {entry['train_loss']:.4f}  {label}")
        if bad >= cfg.patience:
            if verbose:
                print(f"[{tag}] early stopping at epoch {epoch} (best {'val AUC' if by_auc else '-val loss'} "
                      f"{best_auc:.3f})")
            break
    model.load_state_dict(best_state)
    return model, history, time.time() - t0


# ---------------------------------------------------------------------------------------- cross-validation
def stratification_labels(df: pd.DataFrame) -> np.ndarray:
    """LIDC: malignancy (0, 1, 2 = no label); NSCLC: 3 + EGFR status (0, 1, 2 = missing)."""
    lidc = df["malignancy_binary"].fillna(2).astype(int)
    nsclc = 3 + df["egfr_mut"].fillna(2).astype(int)
    return np.where(df["dataset"] == LIDC, lidc, nsclc)


def complexity(model: nn.Module, device, mc_samples: int, crop: int = CROP) -> dict:
    x = torch.rand(1, 1, crop, crop, crop, device=device)
    model.eval()
    out = {"params_M": nets.count_parameters(model) / 1e6}
    try:
        from thop import profile
        macs, _ = profile(copy.deepcopy(model), inputs=(x,), verbose=False)
        out["GFLOPs"] = 2 * macs / 1e9
    except Exception:          # thop not installed or an unsupported op
        out["GFLOPs"] = None
    with torch.no_grad():
        for _ in range(3):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(10):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
    out["inference_ms"] = (time.perf_counter() - t) / 10 * 1000
    out["inference_ms_mc"] = out["inference_ms"] * mc_samples
    return out


def _rows(frame: pd.DataFrame, pred: dict, multitask: bool, fold: int, threshold: float,
          tasks=None) -> pd.DataFrame:
    """One row per case with the outputs of the *trained* heads only (an untrained head is never exported)."""
    tasks = normalise_tasks(tasks, multitask)
    rows = frame[[c for c in ID_COLS if c in frame.columns]].copy()
    rows["fold"], rows["threshold"] = fold, threshold
    has_mal = "mal" in tasks
    rows["p_malignant"] = pred["mal"] if has_mal else math.nan
    rows["uncertainty"] = pred["mal_std"] if has_mal else math.nan
    if multitask and "attr" in tasks:
        attrs = denormalise_attributes(pred["attr"])
        for j, a in enumerate(ATTR_COLS):
            rows[f"attr_{a}"] = attrs[:, j]
    if multitask and "sub" in tasks:
        for j, s in enumerate(SUB_NAMES):
            rows[f"sub_{s}"] = pred["sub"][:, j]
    if multitask and "bio" in tasks:
        for j, b in enumerate(BIO_NAMES):
            rows[f"bio_{b}"] = pred["bio"][:, j]
    return rows


def summarise(oof: pd.DataFrame, multitask: bool, cfg: Config, tasks=None) -> dict:
    """Pooled out-of-fold metrics (fold -1 = ensemble predictions of unlabelled cases, never scored); only the
    trained tasks are scored."""
    tasks = normalise_tasks(tasks, multitask)
    res: dict = {}
    scored = oof[oof["fold"] >= 0]
    lab = scored[scored["mask_mal"] == 1]
    if "mal" in tasks and len(lab) and lab["malignancy_binary"].nunique() == 2:
        res["malignancy"] = evaluate_binary(lab["malignancy_binary"], lab["p_malignant"], lab["threshold"],
                                            cfg.n_bootstrap, cfg.seed)
        res["malignancy"]["n"] = int(len(lab))
        per_fold = [roc_auc_score(g["malignancy_binary"], g["p_malignant"])
                    for _, g in lab.groupby("fold") if g["malignancy_binary"].nunique() == 2]
        res["malignancy"]["fold_AUC"] = per_fold
        res["malignancy"]["fold_AUC_mean"] = float(np.mean(per_fold)) if per_fold else math.nan
        res["malignancy"]["fold_AUC_std"] = float(np.std(per_fold)) if per_fold else math.nan
        res["malignancy"]["uncertainty_mean"] = float(lab["uncertainty"].mean())
        wrong = (lab["p_malignant"] >= lab["threshold"]).astype(int) != lab["malignancy_binary"].astype(int)
        res["malignancy"]["uncertainty_wrong_vs_right"] = [float(lab.loc[wrong, "uncertainty"].mean()),
                                                           float(lab.loc[~wrong, "uncertainty"].mean())]
    if not multitask:
        return res
    aux: dict = {}
    sub = scored[scored["mask_sub"] == 1]
    if "sub" in tasks and len(sub):
        y = sub["subtype_label"].astype(int).values
        pred = sub[[f"sub_{s}" for s in SUB_NAMES]].values.argmax(1)
        aux["subtype_balanced_accuracy"] = float(balanced_accuracy_score(y, pred))
        aux["subtype_n"] = int(len(sub))
        aux["subtype_confusion"] = confusion_matrix(y, pred, labels=list(range(len(SUB_NAMES)))).tolist()
    for col, name in zip(BIO_COLS, BIO_NAMES):
        if "bio" not in tasks:
            break
        g = scored[scored[f"mask_{col}"] == 1]
        y, p = g[col].astype(int).values, g[f"bio_{name}"].values
        entry = {"n_pos": int(y.sum()), "n_neg": int(len(y) - y.sum())}
        if len(np.unique(y)) == 2:
            lo, hi = bootstrap_auc_ci(y, p, cfg.n_bootstrap, cfg.seed)
            entry.update({"AUC": float(roc_auc_score(y, p)), "AUC_CI_low": lo, "AUC_CI_high": hi})
        aux[name] = entry
    att = scored[scored["mask_attr"] == 1]
    if "attr" in tasks and len(att):
        aux["attribute_MAE"] = {a: float(np.mean(np.abs(att[f"attr_{a}"] - att[a]))) for a in ATTR_COLS}
    res["aux"] = aux
    return res


def cross_validate(arch: str, table: pd.DataFrame, cache: PatchCache, out_dir: str | Path,
                   multitask: bool = False, cfg: Config | None = None, device=None, verbose: bool = True,
                   tasks=None):
    """Run the k-fold CV of one architecture; returns (results dict, out-of-fold DataFrame).
    ``tasks``: subset of ``TASKS`` for a multi-task network (default: all four)."""
    cfg = cfg or config_for(arch)
    tasks = normalise_tasks(tasks, multitask)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = model_name(arch, multitask, tasks)
    slug = slugify(name)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # The folds (and the inner train / validation split) are made on the whole table, so a patient is in the same
    # fold for every model and every task subset; a model then uses only the rows with a label for its tasks.
    full = table.reset_index(drop=True)
    in_task = np.ones(len(full), dtype=bool) if tasks == TASKS else task_mask(full, tasks).to_numpy(dtype=bool)
    data, extra = full[in_task].reset_index(drop=True), full[~in_task].reset_index(drop=True)
    strata, groups = stratification_labels(full), full["patient_id"].values
    outer = StratifiedGroupKFold(n_splits=cfg.folds, shuffle=True, random_state=cfg.seed)

    oof, states, thresholds, histories, times, stitches = [], [], [], [], [], []
    for k, (dev_idx, test_idx) in enumerate(outer.split(full, strata, groups)):
        dev = full.iloc[dev_idx]
        inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=cfg.seed)
        tr, va = next(inner.split(dev, strata[dev_idx], groups[dev_idx]))
        keep = in_task[dev_idx]
        train_df, val_df = dev.iloc[tr][keep[tr]], dev.iloc[va][keep[va]]
        test_df = full.iloc[test_idx][in_task[test_idx]]
        for a, b in [(train_df, val_df), (train_df, test_df), (val_df, test_df)]:
            assert not set(a["patient_id"]) & set(b["patient_id"]), "patient leakage between splits"

        seed_everything(cfg.seed + k)
        model = nets.build(arch, multitask).to(device)
        model, hist, t = fit(model, train_df, val_df, cache, cfg, multitask, device, f"{name} fold {k}", verbose,
                             tasks)
        thr = math.nan
        if "mal" in tasks:
            val_lab = val_df[val_df["mask_mal"] == 1]
            p_val = predict(model, val_lab, cache, cfg, multitask, device, cfg.mc_samples)["mal"]
            thr = youden_threshold(val_lab["malignancy_binary"].astype(int).values, p_val)
        if hasattr(model, "stitch_weights"):
            stitches.append(model.stitch_weights())
        pred = predict(model, test_df, cache, cfg, multitask, device, cfg.mc_samples)
        oof.append(_rows(test_df, pred, multitask, k, thr, tasks))
        states.append({n: v.detach().cpu() for n, v in model.state_dict().items()})
        thresholds.append(thr)
        histories.append(pd.DataFrame(hist).assign(fold=k))
        times.append(t)

    if len(extra):   # never used for training -> the fold ensemble gives a fair prediction
        models = []
        for s in states:
            m = nets.build(arch, multitask, pretrained=False).to(device)
            m.load_state_dict(s)
            models.append(m)
        pred = predict(models, extra, cache, cfg, multitask, device, max(cfg.mc_samples // len(models), 1))
        oof.append(_rows(extra, pred, multitask, -1, float(np.mean(thresholds)) if "mal" in tasks else math.nan,
                         tasks))

    oof = pd.concat(oof, ignore_index=True)
    results = {"model_name": name, "arch": arch, "multitask": multitask, "tasks": list(tasks),
               "label_rule": table.attrs.get("label_rule"), "config": asdict(cfg),
               "n_cases": int(len(data)), "n_patients": int(data["patient_id"].nunique()),
               "n_ensemble_only": int(len(extra)), "fold_thresholds": thresholds, "train_time_s": times,
               **summarise(oof, multitask, cfg, tasks), "complexity": complexity(model, device, cfg.mc_samples)}
    if stitches:
        results["cross_stitch_other_column_share"] = stitches
    oof.to_csv(out_dir / f"oof_{slug}.csv", index=False)
    pd.concat(histories).to_csv(out_dir / f"history_{slug}.csv", index=False)
    (out_dir / f"cv_{slug}.json").write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    torch.save({"format": "mosaic-cv-ensemble/1", "arch": arch, "multitask": multitask, "model_name": name,
                "tasks": list(tasks), "crop": CROP, "states": states, "thresholds": thresholds}, out_dir / f"{slug}.pt")
    return results, oof


def results_table(results: list[dict]) -> pd.DataFrame:
    """One row per model, for the report."""
    rows = []
    for r in results:
        m, c = r.get("malignancy", {}), r.get("complexity", {})
        rows.append({"model": r["model_name"], "AUC": m.get("AUC"), "CI_low": m.get("AUC_CI_low"),
                     "CI_high": m.get("AUC_CI_high"), "fold_AUC_mean": m.get("fold_AUC_mean"),
                     "fold_AUC_std": m.get("fold_AUC_std"), "sensitivity": m.get("sensitivity"),
                     "specificity": m.get("specificity"), "F1": m.get("F1"), "Brier": m.get("Brier"),
                     "ECE": m.get("ECE"), "params_M": c.get("params_M"), "GFLOPs": c.get("GFLOPs"),
                     "inference_ms": c.get("inference_ms"), "train_time_min": sum(r.get("train_time_s", [])) / 60})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------ app integration
def export_predictions(mal_oof: pd.DataFrame, mal_name: str, out_csv: str | Path,
                       mt_oof: pd.DataFrame | None = None, mt_name: str | None = None,
                       saliency: dict[str, str] | None = None) -> pd.DataFrame:
    """Write the predictions CSV read by ``PrecomputedModel`` (``python -m mosaic run --predictions ...``).
    Malignancy comes from ``mal_oof``; subtype, biomarkers and (if missing) attributes from ``mt_oof``."""
    attr_cols = [f"attr_{a}" for a in ATTR_COLS]
    keep = ["case_id", "p_malignant", "threshold", "uncertainty", "fold"] + [c for c in attr_cols if c in mal_oof]
    out = mal_oof[keep].rename(columns={"fold": "fold_malignancy"}).assign(model=mal_name)
    if mt_oof is not None:
        cols = [c for c in [f"sub_{s}" for s in SUB_NAMES] + [f"bio_{b}" for b in BIO_NAMES] if c in mt_oof]
        cols += [c for c in attr_cols if c not in out.columns and c in mt_oof]
        out = out.merge(mt_oof[["case_id", *cols, "fold"]].rename(columns={"fold": "fold_biopsy"}),
                        on="case_id", how="outer")
        out["model"] = out["model"].fillna(mal_name)
        out["biopsy_model"] = mt_name
    out["saliency_path"] = [(saliency or {}).get(c, "") for c in out["case_id"]]
    out.to_csv(out_csv, index=False)
    return out


def update_model_cards(mal_results: dict, mt_results: dict | None = None, path: str | Path = CARDS_PATH,
                       source: str = "Stage 3, 5-fold patient-level CV (pooled out-of-fold predictions)") -> ModelCards:
    """Replace the cards with the CV results. The agents use a head only if its card passes the policy in
    ``model_cards.py`` (enough positives, CI above chance, AUC >= 0.70)."""
    cards = ModelCards.from_results(mal_results["malignancy"], (mt_results or {}).get("aux", {}),
                                    mal_results["model_name"], (mt_results or {}).get("model_name", "none"), source)
    if mt_results is None:
        old = ModelCards.load(path)
        cards.heads.update({k: v for k, v in old.heads.items() if k != "malignancy"})
    cards.save(path)
    return cards


# --------------------------------------------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description="Cross-validate one imaging model (Stage 3).")
    ap.add_argument("--data-dir", default=os.environ.get("MOSAIC_DATA_DIR"), help="folder with the patches")
    ap.add_argument("--table", help="metadata CSV (default <data-dir>/master_metadata.csv)")
    ap.add_argument("--arch", default="Small 3D CNN", choices=list(nets.ARCHITECTURES))
    ap.add_argument("--multitask", action="store_true")
    ap.add_argument("--tasks", nargs="+", choices=list(TASKS), help="train only these heads (with --multitask)")
    ap.add_argument("--label-rule", default="pessimistic", choices=["pessimistic", "exclude3"],
                    help="LIDC malignancy label: median >= 3 malignant (default) or Stage 2 (median 3 excluded)")
    ap.add_argument("--out", default="results_s3")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--folds", type=int)
    ap.add_argument("--mc-samples", type=int)
    ap.add_argument("--no-nsclc-v2", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="tiny synthetic dataset, 2 epochs, to test the code")
    args = ap.parse_args(argv)

    from .data import load_table
    overrides = {k: v for k, v in {"epochs": args.epochs, "folds": args.folds,
                                   "mc_samples": args.mc_samples}.items() if v is not None}
    if args.smoke:
        from .synthetic import make_synthetic_dataset
        args.data_dir = make_synthetic_dataset(Path(args.out) / "synthetic_data")
        overrides = {"epochs": 2, "folds": 3, "mc_samples": 3, "num_workers": 0, "n_bootstrap": 50, **overrides}
    if not args.data_dir:
        ap.error("--data-dir (or MOSAIC_DATA_DIR) is required")
    table = load_table(args.data_dir, args.table, nsclc_v2=not args.no_nsclc_v2, label_rule=args.label_rule)
    cache = PatchCache(args.data_dir)
    table = cache.filter_shape(table)
    res, _ = cross_validate(args.arch, table, cache, args.out, args.multitask, config_for(args.arch, **overrides),
                            tasks=args.tasks)
    print(json.dumps({k: res[k] for k in ("model_name", "malignancy", "aux", "complexity") if k in res},
                     indent=2, default=float))


if __name__ == "__main__":
    main()
