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


def inspection_frame(gray, info, gt_mask, alarm, seq, fi) -> np.ndarray:
    """Deployed-pipeline frame for demo videos: status bar over raw | annotated.

    ``info`` is one per-frame record of evaluation.deployment.replay_pipeline (score, boxes,
    regions, y). Yellow: YOLOv8n boxes; severity colour: U-Net outlines; magenta: ground
    truth. The bar turns red while a confirmed alarm is open.
    """
    raw = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    out = raw.copy()
    if gt_mask is not None and gt_mask.any():
        cs, _ = cv2.findContours(
            gt_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(out, cs, -1, (255, 0, 255), 1)
    for r in info["regions"]:
        c = SEVERITY_BGR.get(r["severity"], SEVERITY_BGR["unknown"])
        cv2.polylines(out, [np.array(r["outline"], np.int32)], True, c, 2)
    for b in info["boxes"]:
        x1, y1, x2, y2 = (int(v) for v in b["box"])
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.putText(
            out,
            f"{b['confidence']:.2f}",
            (x1, max(y1 - 4, 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
    h, w = out.shape[:2]
    bar = np.zeros((36, 2 * w, 3), np.uint8)
    if alarm:
        bar[:] = (0, 0, 200)
    txt = f"{seq}  frame {fi}  YOLO {info['score']:.2f}"
    txt += "   ALARM: defect event confirmed" if alarm else ""
    txt += "   [ground truth: defect]" if info["y"] else ""
    cv2.putText(bar, txt, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    legend = "yellow: YOLOv8n box   colour: U-Net outline   magenta: ground truth"
    frame = np.vstack([bar, np.hstack([raw, out])])
    cv2.putText(
        frame,
        legend,
        (w + 10, frame.shape[0] - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return frame
