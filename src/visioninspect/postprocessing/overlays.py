"""Overlays for review and video (spec M3.4, M6.3): raw | overlay side by side."""

from __future__ import annotations

import cv2
import numpy as np

SEVERITY_BGR = {
    "low": (80, 200, 80),
    "medium": (0, 200, 255),
    "critical": (0, 0, 255),
    "unknown": (200, 200, 200),
}


def heatmap(score: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Display-normalised heatmap. Normalisation is for display only, never a probability."""
    x = np.clip((score - lo) / max(hi - lo, 1e-9), 0, 1)
    return cv2.applyColorMap((x * 255).astype(np.uint8), cv2.COLORMAP_JET)


def overlay(
    gray: np.ndarray,
    score=None,
    mask=None,
    regions=(),
    cutline=None,
    lo=0.0,
    hi=1.0,
    text: list[str] | None = None,
    alpha: float = 0.4,
) -> np.ndarray:
    """Raw frame on the left, annotated frame on the right, plus a severity legend."""
    raw = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    out = raw.copy()
    if score is not None:
        out = cv2.addWeighted(out, 1 - alpha, heatmap(score, lo, hi), alpha, 0)
    if cutline is not None and cutline.any():
        out[cutline] = (0.5 * out[cutline] + 0.5 * np.array((255, 255, 0))).astype(np.uint8)
    if mask is not None and mask.any():
        cnts, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(out, cnts, -1, (255, 0, 255), 1)
    for r in regions:
        x, y, w, h = (int(v) for v in r.box)
        sev = r.severity.removesuffix("_estimate")
        c = SEVERITY_BGR.get(sev, SEVERITY_BGR["unknown"])
        cv2.rectangle(out, (x, y), (x + w, y + h), c, 2)
        cv2.putText(
            out,
            f"{r.severity} {r.area_percent:.2f}%",
            (x, max(y - 4, 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            c,
            1,
            cv2.LINE_AA,
        )
    y = 16
    for line in text or []:
        cv2.putText(
            out, line, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA
        )
        y += 16
    legend_y = out.shape[0] - 8
    x = 6
    for name in ("low", "medium", "critical"):
        cv2.rectangle(out, (x, legend_y - 8), (x + 10, legend_y), SEVERITY_BGR[name], -1)
        cv2.putText(
            out,
            name,
            (x + 14, legend_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        x += 70
    return np.hstack([raw, out])
