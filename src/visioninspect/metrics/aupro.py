"""Area under the per-region-overlap curve, shared by every model (spec page 6)."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np


def normalized_area(fpr: np.ndarray, pro: np.ndarray, limit: float) -> float:
    """Trapezoid area of PRO over FPR in [0, limit], divided by ``limit``."""
    fpr, pro = np.asarray(fpr, float), np.asarray(pro, float)
    if not 0 < limit <= 1:
        raise ValueError("limit must be in (0, 1]")
    if np.any(np.diff(fpr) < 0) or fpr[0] > 0 or fpr[-1] < limit:
        raise ValueError("fpr must be sorted, start at 0 and reach the limit")
    keep = fpr < limit
    x = np.append(fpr[keep], limit)
    y = np.append(pro[keep], np.interp(limit, fpr, pro))
    return float(np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2) / limit)


def pro_curve(
    scores: Sequence[np.ndarray],
    masks: Sequence[np.ndarray],
    valid: Sequence[np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact FPR and PRO at every distinct score. Higher score means more anomalous.

    Regions are 8-connected components of the true mask. Pixels outside ``valid`` are ignored.
    Holds all pixels in memory, so subsample frames for very large sets.
    """
    all_scores, d_pro, d_fp, regions = [], [], [], 0
    for k, (score, mask) in enumerate(zip(scores, masks, strict=True)):
        if score.shape != mask.shape:
            raise ValueError("score map and mask shapes differ")
        if not np.isfinite(score).all():
            raise ValueError("score map contains non-finite values")
        ok = np.ones(mask.shape, bool) if valid is None else valid[k].astype(bool)
        truth = (mask > 0) & ok
        n, comp = cv2.connectedComponents(truth.astype(np.uint8), connectivity=8)
        sizes = np.bincount(comp.ravel(), minlength=n).astype(float)
        weight = 1.0 / sizes.clip(min=1)
        weight[0] = 0.0
        regions += n - 1
        all_scores.append(score[ok])
        d_pro.append(weight[comp[ok]])
        d_fp.append(~truth[ok])
    s, p, f = map(np.concatenate, (all_scores, d_pro, d_fp))
    if regions == 0 or not f.any():
        raise ValueError("AUPRO needs at least one defect region and one normal pixel")
    order = np.argsort(-s, kind="stable")
    s = s[order]
    last_of_tie = np.append(np.flatnonzero(np.diff(s)), s.size - 1)
    pro = np.cumsum(p[order])[last_of_tie] / regions
    fpr = np.cumsum(f[order])[last_of_tie] / f.sum()
    return np.append(0.0, fpr), np.append(0.0, pro)


def aupro(scores, masks, limit: float = 0.05, valid=None) -> float:
    return normalized_area(*pro_curve(scores, masks, valid), limit)
