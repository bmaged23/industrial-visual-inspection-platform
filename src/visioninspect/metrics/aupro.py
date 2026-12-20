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


class AUPROAccumulator:
    """Streaming AUPRO over fixed score bins, for full splits that do not fit in memory.

    Scores are clipped into ``[lo, hi]``; take the range from validation statistics. With
    enough bins the result matches :func:`aupro` (tested). Regions are 8-connected per image.
    """

    def __init__(self, lo: float, hi: float, bins: int = 8192):
        if not hi > lo:
            raise ValueError("hi must exceed lo")
        self.lo, self.hi, self.bins = float(lo), float(hi), int(bins)
        self.normal = np.zeros(self.bins, np.int64)
        self.region = np.zeros(self.bins, np.float64)
        self.regions = 0

    def _bin(self, s: np.ndarray) -> np.ndarray:
        b = ((s - self.lo) / (self.hi - self.lo) * self.bins).astype(np.int64)
        return b.clip(0, self.bins - 1)

    def update(self, score: np.ndarray, mask: np.ndarray, valid: np.ndarray | None = None):
        if score.shape != mask.shape:
            raise ValueError("score map and mask shapes differ")
        ok = np.ones(mask.shape, bool) if valid is None else valid.astype(bool)
        truth = (mask > 0) & ok
        n, comp = cv2.connectedComponents(truth.astype(np.uint8), connectivity=8)
        s, c = score[ok], comp[ok]
        self.normal += np.bincount(self._bin(s[c == 0]), minlength=self.bins)
        if n > 1:
            sizes = np.bincount(c, minlength=n).astype(float)
            pos = c > 0
            np.add.at(self.region, self._bin(s[pos]), 1.0 / sizes[c[pos]])
            self.regions += n - 1

    def curve(self) -> tuple[np.ndarray, np.ndarray]:
        if self.regions == 0 or self.normal.sum() == 0:
            raise ValueError("AUPRO needs at least one defect region and one normal pixel")
        fpr = np.append(0.0, np.cumsum(self.normal[::-1]) / self.normal.sum())
        pro = np.append(0.0, np.cumsum(self.region[::-1]) / self.regions)
        return fpr, pro.clip(max=1.0)

    def compute(self, limit: float = 0.05) -> float:
        return normalized_area(*self.curve(), limit)
