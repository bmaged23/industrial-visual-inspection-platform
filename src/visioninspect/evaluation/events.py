"""One-to-one matching of predicted and verified physical events (spec M4.4).

A predicted event matches a ground-truth event when they share at least ``min_shared_frames``
frames and, on at least one shared frame, the predicted box and the true box have
IoU >= ``iou_min`` (start at 0.3, tune on validation only). The assignment is one-to-one
(Hungarian on the number of spatially agreeing frames), so each physical event counts once.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from visioninspect.metrics.overlap import box_iou
from visioninspect.metrics.ranking import prf


@dataclass(frozen=True)
class MatchConfig:
    iou_min: float = 0.3
    min_shared_frames: int = 1


def _agreement(pred: dict, gt: dict, cfg: MatchConfig) -> int:
    if pred["sequence_id"] != gt["sequence_id"]:
        return 0
    shared = set(pred["frame_boxes"]) & set(gt["frame_boxes"])
    if len(shared) < cfg.min_shared_frames:
        return 0
    good = 0
    for f in shared:
        if box_iou([pred["frame_boxes"][f]], [gt["frame_boxes"][f]])[0, 0] >= cfg.iou_min:
            good += 1
    return good


def match_events(pred: list[dict], gt: list[dict], cfg: MatchConfig | None = None) -> dict:
    """Return TP/FP/FN, recall/precision/F1 and the matched pairs.

    Each event dict needs ``sequence_id`` and ``frame_boxes`` {frame: (x1, y1, x2, y2)}.
    """
    cfg = cfg or MatchConfig()
    pairs = []
    if pred and gt:
        score = np.array([[_agreement(p, g, cfg) for g in gt] for p in pred])
        rows, cols = linear_sum_assignment(-score)
        pairs = [(int(r), int(c)) for r, c in zip(rows, cols, strict=True) if score[r, c] > 0]
    tp = len(pairs)
    out = prf(tp, len(pred) - tp, len(gt) - tp)
    out["pairs"] = pairs
    out["missed"] = sorted(set(range(len(gt))) - {c for _, c in pairs})
    out["false_alarms"] = sorted(set(range(len(pred))) - {r for r, _ in pairs})
    return out


def false_events_per_minute(n_false: int, monitored_frames: int, fps: float = 30.0) -> dict:
    minutes = monitored_frames / fps / 60
    return {
        "false_events": n_false,
        "monitored_minutes": minutes,
        "false_events_per_minute": n_false / minutes if minutes else None,
    }


def gt_frame_boxes(manifest, store, event: dict) -> dict:
    """Per-frame union box of the true defect mask for a ground-truth event."""
    from visioninspect.postprocessing.localization import boxes_from_mask

    rows = manifest[
        (manifest["sequence_id"] == event["sequence_id"])
        & manifest["frame_index"].between(event["start_frame"], event["end_frame"])
        & (manifest["binary_label"] == 1)
    ]
    out = {}
    for _, r in rows.iterrows():
        img, d, _ = store.sample(r)
        b = boxes_from_mask(d)
        if len(b):
            out[int(r["frame_index"])] = (
                b[:, 0].min(),
                b[:, 1].min(),
                b[:, 2].max(),
                b[:, 3].max(),
            )
    return out
