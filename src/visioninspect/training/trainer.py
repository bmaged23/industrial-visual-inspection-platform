"""Training loop for the supervised ResNet-18 classifier and ResNet-34 U-Net (spec M1.4).

Selection: validation AP (classifier) or validation pixel AUPRO@5% (U-Net). Early stopping on
the selection metric. Checkpoints hold model, optimiser, epoch and history so an interrupted
Colab/Kaggle session resumes with ``resume=True``. The test split is never touched here.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from visioninspect.data.frames import FrameStore
from visioninspect.data.loaders import AugmentConfig, FrameDataset, positive_weight
from visioninspect.metrics.aupro import AUPROAccumulator
from visioninspect.metrics.ranking import auroc, average_precision
from visioninspect.mlops.provenance import environment
from visioninspect.models.supervised import ResNetUNet, resnet18_classifier, unet_loss, weighted_bce


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class TrainConfig:
    model: str
    input_size: tuple[int, int]
    epochs: int
    patience: int
    batch_size: int
    lr: float
    weight_decay: float = 1e-4
    pretrained: bool = True
    num_workers: int = 4
    seed: int = 42
    select_metric: str = ""
    max_train_frames: int | None = None  # smoke mode
    max_val_frames: int | None = None
    overfit_batches: int = 0  # >0: train and validate on the same few training batches
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict) -> TrainConfig:
        keys = cls.__dataclass_fields__.keys()
        kw = {k: v for k, v in d.items() if k in keys}
        kw["input_size"] = tuple(kw["input_size"])
        kw["extra"] = {k: v for k, v in d.items() if k not in keys}
        return cls(**kw)


def _subset(ds, n, seed):
    if n is None or n >= len(ds):
        return ds
    # Keep every positive if possible: smoke runs must see both classes.
    labels = ds.df["binary_label"].to_numpy()
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(labels == 1)
    neg = np.flatnonzero(labels == 0)
    k_pos = min(len(pos), max(1, n // 4))
    idx = np.concatenate(
        [
            rng.choice(pos, k_pos, replace=False),
            rng.choice(neg, min(len(neg), n - k_pos), replace=False),
        ]
    )
    return Subset(ds, sorted(idx.tolist()))


def build_model(cfg: TrainConfig) -> torch.nn.Module:
    if cfg.model == "resnet18":
        return resnet18_classifier(cfg.pretrained)
    if cfg.model == "unet":
        return ResNetUNet(cfg.pretrained)
    raise ValueError(f"unknown supervised model {cfg.model}")


@torch.no_grad()
def evaluate(model, loader, cfg: TrainConfig, device, return_scores: bool = False):
    model.eval()
    scores, labels = [], []
    acc = AUPROAccumulator(0.0, 1.0, 4096) if cfg.model == "unet" else None
    for b in loader:
        x = b["image"].to(device)
        out = model(x)
        if cfg.model == "resnet18":
            s = torch.sigmoid(out.squeeze(1)).cpu().numpy()
        else:
            prob = torch.sigmoid(out).cpu().numpy()[:, 0]
            valid = b["valid"].numpy()[:, 0]
            s = np.array([p[v].max() if v.any() else 0.0 for p, v in zip(prob, valid, strict=True)])
            for p, m, v in zip(prob, b["defect"].numpy()[:, 0], valid, strict=True):
                acc.update(p, m, v)
        scores.append(s)
        labels.append(b["label"].numpy())
    y, s = np.concatenate(labels), np.concatenate(scores)
    out = {"val_auroc": auroc(y, s), "val_ap": average_precision(y, s), "val_frames": len(y)}
    if acc is not None:
        try:
            out["val_aupro_5"] = acc.compute(0.05)
            out["val_aupro_30"] = acc.compute(0.30)
        except ValueError:
            out["val_aupro_5"] = out["val_aupro_30"] = None
    if return_scores:
        return out, s
    return out


def train(
    cfg: TrainConfig,
    manifest: pd.DataFrame,
    data_root: str | Path,
    out_dir: str | Path,
    resume: bool = False,
    log=print,
) -> dict:
    seed_everything(cfg.seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    store = FrameStore(data_root)
    train_df = manifest[manifest["split"] == "train"]
    val_df = manifest[manifest["split"] == "val"]
    if "test" in set(train_df["split"]) | set(val_df["split"]):
        raise AssertionError("test frames must never reach training")
    pos_w = positive_weight(train_df["binary_label"])
    train_ds = FrameDataset(train_df, store, cfg.input_size, AugmentConfig(), cfg.seed)
    val_ds = FrameDataset(val_df, store, cfg.input_size, None, cfg.seed)
    train_set = _subset(train_ds, cfg.max_train_frames, cfg.seed)
    val_set = _subset(val_ds, cfg.max_val_frames, cfg.seed)
    if cfg.overfit_batches:
        n = cfg.overfit_batches * cfg.batch_size
        train_set = _subset(
            FrameDataset(train_df, store, cfg.input_size, None, cfg.seed), n, cfg.seed
        )
        val_set = train_set
    workers = cfg.num_workers if device.type == "cuda" else 0
    tl = DataLoader(
        train_set,
        cfg.batch_size,
        shuffle=True,
        num_workers=workers,
        drop_last=False,
        generator=torch.Generator().manual_seed(cfg.seed),
    )
    vl = DataLoader(val_set, cfg.batch_size, shuffle=False, num_workers=workers)

    model = build_model(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    select = cfg.select_metric or ("val_ap" if cfg.model == "resnet18" else "val_aupro_5")

    state = {"epoch": 0, "best": -1.0, "best_epoch": -1, "history": [], "bad_epochs": 0}
    last = out / "last.pt"
    if resume and last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        state = ck["state"]
        log(f"resumed at epoch {state['epoch']}")

    t0 = time.time()
    for epoch in range(state["epoch"], cfg.epochs):
        train_ds.set_epoch(epoch)
        model.train()
        losses = []
        for b in tl:
            x = b["image"].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=amp):
                logits = model(x)
                if cfg.model == "resnet18":
                    loss = weighted_bce(logits.squeeze(1), b["label"].to(device), pos_w)
                else:
                    loss = unet_loss(logits, b["defect"].to(device), pos_w, b["valid"].to(device))
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss))
        metrics = evaluate(model, vl, cfg, device)
        metrics |= {
            "epoch": epoch + 1,
            "train_loss": float(np.mean(losses)),
            "elapsed_s": time.time() - t0,
        }
        state["history"].append(metrics)
        value = metrics.get(select)
        value = -1.0 if value is None else value
        improved = value > state["best"]
        if improved:
            state.update(best=value, best_epoch=epoch + 1, bad_epochs=0)
            torch.save(
                {"model": model.state_dict(), "config": cfg.__dict__, "metrics": metrics},
                out / "best.pt",
            )
        else:
            state["bad_epochs"] += 1
        state["epoch"] = epoch + 1
        torch.save(
            {"model": model.state_dict(), "optimizer": opt.state_dict(), "state": state}, last
        )
        log(
            json.dumps(
                {k: (round(v, 5) if isinstance(v, float) else v) for k, v in metrics.items()}
            )
        )
        if state["bad_epochs"] >= cfg.patience:
            log(f"early stop after {state['bad_epochs']} epochs without improvement")
            break

    # Final scoring of the best checkpoint on the FULL validation split. Per-epoch selection may
    # use a validation subset (max_val_frames) to save GPU time; reported numbers never do.
    final = {}
    if (out / "best.pt").exists() and not cfg.overfit_batches:
        ck = torch.load(out / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        full = DataLoader(val_ds, cfg.batch_size, shuffle=False, num_workers=workers)
        final, s = evaluate(model, full, cfg, device, return_scores=True)
        pd.DataFrame(
            {
                "image_path": val_df["image_path"].to_numpy(),
                "label": val_df["binary_label"].to_numpy(),
                "image_score": s,
            }
        ).to_parquet(out / "val_scores.parquet", index=False)
        log(json.dumps({"final_full_val": final}, default=str))

    summary = {
        "model": cfg.model,
        **final,
        "select_metric": select,
        "best": state["best"],
        "best_epoch": state["best_epoch"],
        "epochs_run": state["epoch"],
        "pos_weight": pos_w,
        "cleaned_annotations": getattr(store, "clean", False),
        "train_frames": len(train_set),
        "val_frames": len(val_set),
        "wall_time_s": time.time() - t0,
        "device": str(device),
        "config": cfg.__dict__,
        "environment": environment(),
        "history": state["history"],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    store.close()
    return summary
