"""Threshold-free ranking metrics and operating points (spec page 6), NumPy only."""

from __future__ import annotations

import numpy as np


def _check(y, s):
    y = np.asarray(y).astype(bool).ravel()
    s = np.asarray(s, float).ravel()
    if y.shape != s.shape:
        raise ValueError("labels and scores differ in length")
    if not np.isfinite(s).all():
        raise ValueError("scores contain non-finite values")
    return y, s


def auroc(y, s) -> float | None:
    """Mann-Whitney AUROC with ties counted as one half. None if one class is absent."""
    y, s = _check(y, s)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    sorted_s = s[order]
    # average ranks for ties
    _, first, counts = np.unique(sorted_s, return_index=True, return_counts=True)
    avg = first + (counts + 1) / 2.0
    ranks[order] = np.repeat(avg, counts)
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(y, s) -> float | None:
    """Area under the precision-recall step curve (AUPRC), ties grouped. None if no positives."""
    y, s = _check(y, s)
    if not y.any():
        return None
    order = np.argsort(-s, kind="mergesort")
    y, s = y[order], s[order]
    last = np.append(np.flatnonzero(np.diff(s)), len(s) - 1)
    tp = np.cumsum(y)[last]
    fp = (last + 1) - tp
    precision = tp / (tp + fp)
    recall = tp / y.sum()
    return float(np.sum(np.diff(np.append(0.0, recall)) * precision))


def counts(y, pred) -> dict[str, int]:
    y = np.asarray(y, bool)
    p = np.asarray(pred, bool)
    return {
        "tp": int((y & p).sum()),
        "fp": int((~y & p).sum()),
        "fn": int((y & ~p).sum()),
        "tn": int((~y & ~p).sum()),
    }


def prf(tp: int, fp: int, fn: int, tn: int | None = None) -> dict:
    """Recall, precision, F1, and FPR when ``tn`` is given. Undefined values are None."""
    r = tp / (tp + fn) if tp + fn else None
    p = tp / (tp + fp) if tp + fp else None
    f1 = None if r is None or p is None else (2 * p * r / (p + r) if p + r else 0.0)
    out = {"tp": tp, "fp": fp, "fn": fn, "recall": r, "precision": p, "f1": f1}
    if tn is not None:
        out |= {"tn": tn, "fpr": fp / (fp + tn) if fp + tn else None}
    return out


def threshold_for_recall(y, s, target: float) -> float | None:
    """Highest threshold with recall >= target, i.e. best precision under the recall target.

    Calibrate on validation only (spec M2.3).
    """
    y, s = _check(y, s)
    pos = np.sort(s[y])[::-1]
    if pos.size == 0:
        return None
    k = min(max(int(np.ceil(target * pos.size)), 1), pos.size)
    return float(pos[k - 1])
