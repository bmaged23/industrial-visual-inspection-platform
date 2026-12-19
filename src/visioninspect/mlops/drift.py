"""Drift monitoring (spec page 11). Drift is evidence for human review, not proof of
degraded accuracy, and never triggers automatic promotion."""

from __future__ import annotations

from collections import deque

import numpy as np


def psi(reference, current, bins: int = 10, eps: float = 1e-6) -> float:
    """Population stability index with quantile bins from the reference window."""
    ref = np.asarray(reference, float)
    cur = np.asarray(current, float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        edges = np.linspace(ref.min() - eps, ref.max() + eps, bins + 1)
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.histogram(ref, edges)[0] / len(ref) + eps
    q = np.histogram(cur, edges)[0] / len(cur) + eps
    return float(np.sum((q - p) * np.log(q / p)))


def frame_stats(gray: np.ndarray) -> dict:
    g = gray.astype(np.float32)
    return {"brightness": float(g.mean()), "contrast": float(g.std())}


class DriftMonitor:
    """Windows of ``window`` frames; flags drift when PSI > ``threshold`` in ``consecutive``
    windows in a row for any tracked feature (brightness, contrast, anomaly score)."""

    def __init__(
        self,
        reference: dict[str, np.ndarray],
        window: int = 1000,
        threshold: float = 0.2,
        consecutive: int = 3,
    ):
        self.reference = {k: np.asarray(v, float) for k, v in reference.items()}
        self.window, self.threshold, self.consecutive = window, threshold, consecutive
        self.buf = {k: [] for k in self.reference}
        self.history: deque[dict] = deque(maxlen=100)
        self.streak = 0

    def update(self, values: dict[str, float]) -> dict | None:
        for k in self.buf:
            if k in values:
                self.buf[k].append(values[k])
        if min(len(v) for v in self.buf.values()) < self.window:
            return None
        res = {k: psi(self.reference[k], v) for k, v in self.buf.items()}
        self.buf = {k: [] for k in self.reference}
        drifted = max(res.values()) > self.threshold
        self.streak = self.streak + 1 if drifted else 0
        rec = {
            "psi": res,
            "drifted_window": drifted,
            "drift_alert": self.streak >= self.consecutive,
            "action": "human review required" if self.streak >= self.consecutive else None,
        }
        self.history.append(rec)
        return rec
