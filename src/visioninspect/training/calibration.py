"""Validation-only threshold calibration (spec M2.3) and thresholds.yaml serialisation."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import yaml

from visioninspect.metrics.overlap import mask_dice
from visioninspect.metrics.ranking import threshold_for_recall


def image_threshold(labels, scores, target_recall: float = 0.95) -> dict:
    t = threshold_for_recall(labels, scores, target_recall)
    if t is None:
        return {"image": None, "status": "FAILED: no positive validation frames"}
    y = np.asarray(labels, bool)
    p = np.asarray(scores) >= t
    tp, fp = int((y & p).sum()), int((~y & p).sum())
    return {
        "image": float(t),
        "target_recall": float(target_recall),
        "val_recall": float(tp / max(int(y.sum()), 1)),
        "val_precision": float(tp / max(tp + fp, 1)),
        "status": "ok",
    }


def pixel_threshold(
    maps, masks, valids=None, candidates: int = 200, max_normal_fpr: float = 0.01
) -> dict:
    """Pixel threshold maximising mean Dice on defect frames, subject to a normal-pixel FPR
    constraint over all frames. Returns status FAILED when no candidate satisfies it."""
    valids = valids or [np.ones(m.shape, bool) for m in masks]
    allv = np.concatenate([m[v].ravel() for m, v in zip(maps, valids, strict=True)])
    normal = np.concatenate(
        [m[v & ~g.astype(bool)].ravel() for m, g, v in zip(maps, masks, valids, strict=True)]
    )
    grid = np.unique(np.quantile(allv, np.linspace(0.5, 0.9999, candidates)))
    best = None
    for t in grid:
        fpr = float((normal >= t).mean()) if normal.size else 0.0
        if fpr > max_normal_fpr:
            continue
        dices = [
            mask_dice(m >= t, g, v) for m, g, v in zip(maps, masks, valids, strict=True) if g.any()
        ]
        d = float(np.mean(dices)) if dices else 0.0
        if best is None or d > best["val_dice"]:
            best = {"pixel": float(t), "val_dice": d, "val_normal_pixel_fpr": fpr}
    if best is None:
        return {"pixel": None, "status": f"FAILED: no threshold with FPR <= {max_normal_fpr}"}
    return {**best, "max_normal_fpr": max_normal_fpr, "status": "ok"}


def freeze(path: str | Path, model: str, values: dict, evidence: str) -> None:
    """Write one model's thresholds into thresholds.yaml with provenance."""
    path = Path(path)
    doc = yaml.safe_load(path.read_text()) if path.exists() else {}
    doc = doc or {}
    doc.setdefault("models", {})[model] = {
        **values,
        "calibrated_on": "validation",
        "frozen_utc": datetime.now(UTC).isoformat(),
        "evidence": evidence,
    }
    path.write_text(yaml.safe_dump(doc, sort_keys=False))


def load(path: str | Path, model: str) -> dict:
    doc = yaml.safe_load(Path(path).read_text()) or {}
    return (doc.get("models") or {}).get(model, {})
