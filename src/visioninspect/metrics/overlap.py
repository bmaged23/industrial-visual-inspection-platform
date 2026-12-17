"""Mask and box overlap (spec page 6: IoU / Dice; separate box IoU for YOLO)."""

from __future__ import annotations

import numpy as np


def _valid(shape, valid):
    return np.ones(shape, bool) if valid is None else np.asarray(valid, bool)


def mask_iou(pred, truth, valid=None, empty: float = 1.0) -> float:
    v = _valid(np.shape(truth), valid)
    p, t = np.asarray(pred, bool) & v, np.asarray(truth, bool) & v
    union = int((p | t).sum())
    return empty if union == 0 else float((p & t).sum() / union)


def mask_dice(pred, truth, valid=None, empty: float = 1.0) -> float:
    v = _valid(np.shape(truth), valid)
    p, t = np.asarray(pred, bool) & v, np.asarray(truth, bool) & v
    denom = int(p.sum() + t.sum())
    return empty if denom == 0 else float(2 * (p & t).sum() / denom)


def box_iou(a, b) -> np.ndarray:
    """Pairwise IoU of x1, y1, x2, y2 boxes, shape (len(a), len(b))."""
    a = np.asarray(a, float).reshape(-1, 4)
    b = np.asarray(b, float).reshape(-1, 4)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod((rb - lt).clip(min=0), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
