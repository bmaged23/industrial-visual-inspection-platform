"""Replay of the deployed pipeline over a split, frame by frame in camera order, and its scores.

Used to pick nothing: the setting is chosen on validation by the threshold sweep; this module
measures it, on validation (scripts/deployment/build_deployment.py) and once on the sealed test
split (scripts/deployment/evaluate_on_test.py).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from visioninspect.data.constants import FPS
from visioninspect.evaluation.events import MatchConfig, match_events
from visioninspect.utils import say


@dataclass
class Replay:
    per_frame: dict  # (sequence_id, frame_index) -> label, type, score, flag, boxes, regions
    events: list  # confirmed DefectEvents
    confirm_at: dict  # event_id -> frame the alarm fired on
    latency_ms: np.ndarray
    unet_latency_ms: np.ndarray


def replay_pipeline(pipe, frames_df, store, progress_every: int = 1000) -> Replay:
    """Run the deployed pipeline over every frame of ``frames_df`` in order per sequence, as a
    camera would deliver them. Returns per-frame outputs, confirmed events and the frame each
    event confirmed on (when its alarm fired)."""
    per_frame, events, confirm_at = {}, [], {}
    order = frames_df.sort_values(["sequence_id", "frame_index"])
    t0, cur, lat, unet_lat = time.time(), None, [], []
    for k, (_, r) in enumerate(order.iterrows(), 1):
        seq, fi = r["sequence_id"], int(r["frame_index"])
        if seq != cur:
            if cur is not None:
                events += [e for e in pipe.close(cur) if e.confirmed]
            cur = seq
        out = pipe.process(store.sample(r)[0], seq, fi)
        for a in out["alerts"]:
            if a["type"] == "event_confirmed":
                confirm_at[a["event_id"]] = fi
        lat.append(out["timing_ms"]["total"])
        if out["flagged"] and pipe.unet is not None:
            unet_lat.append(out["timing_ms"]["unet"])
        per_frame[seq, fi] = {
            "y": int(r["binary_label"]),
            "type": r["label_name"],
            "score": out["screen_score"],
            "flagged": out["flagged"],
            "boxes": out["boxes"],
            "regions": out["regions"],
        }
        if k % progress_every == 0 or k == len(order):
            el = time.time() - t0
            say(
                f"replay {k}/{len(order)} frames, {k / el:.1f} fps incl. decode, "
                f"ETA {(len(order) - k) / (k / el) / 60:.1f} min"
            )
    events += [e for e in pipe.close(cur) if e.confirmed]
    return Replay(per_frame, events, confirm_at, np.array(lat), np.array(unet_lat))


def score_replay(rep: Replay, gt: list[dict], frames_df) -> dict:
    """Event and frame metrics of a replay against ground-truth events, matched exactly as the
    validation sweep matches them (IoU >= 0.3 on at least one shared frame)."""
    per_frame, events, confirm_at, lat, unet_lat = (
        rep.per_frame,
        rep.events,
        rep.confirm_at,
        rep.latency_ms,
        rep.unet_latency_ms,
    )
    ev = [
        {"sequence_id": e.sequence_id, "frame_boxes": {int(f): b for f, b in e.frame_boxes.items()}}
        for e in events
    ]
    m = match_events(ev, gt, MatchConfig())
    mt = match_events(ev, gt, MatchConfig(iou_min=0.0))  # time overlap only, as on val
    y = np.array([v["y"] for v in per_frame.values()])
    f = np.array([v["flagged"] for v in per_frame.values()])
    hours = len(y) / FPS / 3600
    matched = {g: p for p, g in m["pairs"]}
    gt_rows = []
    for i, g in enumerate(gt):
        rows = frames_df[
            (frames_df["sequence_id"] == g["sequence_id"])
            & frames_df["frame_index"].between(g["start_frame"], g["end_frame"])
            & (frames_df["binary_label"] == 1)
        ]
        best = max(
            (per_frame[g["sequence_id"], int(fi)]["score"] for fi in rows["frame_index"]),
            default=0.0,
        )
        rec = {
            "sequence_id": g["sequence_id"],
            "start_frame": g["start_frame"],
            "end_frame": g["end_frame"],
            "defect_type": rows["label_name"].mode().iat[0] if len(rows) else "?",
            "caught": i in matched,
            "best_yolo_score": round(float(best), 3),
        }
        if i in matched:
            e = events[matched[i]]
            c = confirm_at.get(e.event_id, e.start_frame)
            rec["alarm_frame"] = c
            rec["alarm_delay_frames_after_defect_start"] = int(c - g["start_frame"])
        gt_rows.append(rec)
    per_seq = {}
    for seq in sorted(frames_df["sequence_id"].unique()):
        n = int((frames_df["sequence_id"] == seq).sum())
        gi = [i for i, g in enumerate(gt) if g["sequence_id"] == seq]
        pi = [i for i, e in enumerate(events) if e.sequence_id == seq]
        per_seq[seq] = {
            "frames": n,
            "events_true": len(gi),
            "events_caught": sum(i in matched for i in gi),
            "false_events": sum(i in m["false_alarms"] for i in pi),
        }
    by_type = (
        pd.DataFrame(gt_rows).groupby("defect_type")["caught"].agg(["count", "sum"]).astype(int)
        if gt_rows
        else pd.DataFrame()
    )
    return {
        "frames": int(len(y)),
        "monitored_minutes": len(y) / FPS / 60,
        "events_true": len(gt),
        "events_caught": len(gt) - len(m["missed"]),
        "event_recall": m["recall"],
        "event_precision": m["precision"],
        "false_events": len(m["false_alarms"]),
        "false_events_per_hour": len(m["false_alarms"]) / hours,
        "events_caught_time_overlap_only": len(gt) - len(mt["missed"]),
        "false_events_time_overlap_only": len(mt["false_alarms"]),
        "frame_recall": float((f & (y == 1)).sum() / max(int(y.sum()), 1)),
        "frame_fpr": float((f & (y == 0)).sum() / max(int((y == 0).sum()), 1)),
        "frames_flagged": int(f.sum()),
        "pipeline_ms_p50": float(np.percentile(lat, 50)),
        "pipeline_ms_p95": float(np.percentile(lat, 95)),
        "pipeline_ms_p99": float(np.percentile(lat, 99)),
        "unet_ms_p50_on_flagged": float(np.percentile(unet_lat, 50)) if len(unet_lat) else None,
        "by_defect_type": {
            k: {"events": int(r["count"]), "caught": int(r["sum"])} for k, r in by_type.iterrows()
        },
        "per_sequence": per_seq,
        "events": gt_rows,
        "note": "pipeline time per frame excludes image decode; frames in order per sequence",
    }
