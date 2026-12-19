"""Why defect events are missed on validation, and what raising recall would cost (val only).

Uses the per-frame scores the threshold sweep saved (scripts/threshold_sweep.py --phase score).

1. Per ground-truth event: defect type, length, mask size, best YOLOv8n confidence and U-Net
   score inside the event, frames over the alarm threshold, caught or missed by the deployed
   setting (configs/deploy.yaml).
2. Options to catch more, each with its false events on validation:
   a. lower YOLOv8n threshold (deployed tracker)
   b. "either" screen: a frame is flagged when YOLOv8n >= its threshold OR U-Net >= t_u; U-Net
      regions localize the frames only U-Net flagged
   c. same as b with the tracker confirming on 2 hits instead of 3
Never reads the test split.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from visioninspect.data.frames import FrameStore
from visioninspect.evaluation.events import MatchConfig, gt_frame_boxes, match_events
from visioninspect.inference.pipeline import DeployConfig
from visioninspect.postprocessing.event_tracker import (
    Detection,
    EventTracker,
    TrackerConfig,
    candidate_gt_events,
)
from visioninspect.postprocessing.localization import severity

FPS = 30.0


def say(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--yolo", required=True, help="comma-separated score shards, in order")
    ap.add_argument("--unet", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--manifest", default="data/manifest.parquet")
    ap.add_argument("--deploy", default="configs/deploy.yaml")
    ap.add_argument("--out", default="reports/deploy")
    a = ap.parse_args(argv)
    cfg = DeployConfig.from_yaml(a.deploy)
    man = pd.read_parquet(a.manifest)
    val = man[man["split"] == "val"]  # the test split is never read here
    store = FrameStore(a.data)

    def load(spec):
        return [f for p in spec.split(",") for f in json.loads(Path(p).read_text())["frames"]]

    y, u = load(a.yolo), load(a.unet)
    assert [(f["seq"], f["fi"]) for f in y] == [(f["seq"], f["fi"]) for f in u]
    ys = np.array([f["score"] for f in y])
    us = np.array([f["score"] for f in u])
    lab = np.array([f["y"] for f in y])
    idx = {(f["seq"], f["fi"]): i for i, f in enumerate(y)}
    h, w = store.sample(val.iloc[0])[0].shape[:2]
    hours = len(y) / FPS / 3600
    gt = candidate_gt_events(val)
    for e in gt:
        e["frame_boxes"] = gt_frame_boxes(val, store, e)
    gt = [e for e in gt if e["frame_boxes"]]
    say(f"{len(y)} frames, {len(gt)} events, {hours * 60:.2f} min")

    def ybox(i, t):
        out = []
        for x1, y1, x2, y2, c in y[i]["boxes"]:
            if c >= t:
                pct = 100.0 * max(x2 - x1, 0) * max(y2 - y1, 0) / (w * h)
                out.append((x1, y1, x2, y2, c, severity(pct) + "_estimate", pct))
        return out

    def ureg(i, p=0.5, amin=1):
        return [
            (x, yy, x + bw, yy + bh, us[i], severity(pct), pct)
            for x, yy, bw, bh, area, pct in u[i]["regions"][str(p)]
            if area >= amin
        ]

    def run(ty, tu=None, tracker=cfg.tracker, upix=0.5, umin=1):
        events, tr, cur = [], None, None
        for i, f in enumerate(y):
            if f["seq"] != cur:
                if tr:
                    events += [e for e in tr.close() if e.confirmed]
                tr, cur = EventTracker(f["seq"], "a", "a", tracker), f["seq"]
            ds = []
            if ys[i] >= ty:
                ds = ybox(i, ty)
            elif tu is not None and us[i] >= tu:
                ds = ureg(i, upix, umin)
            tr.update(f["fi"], [Detection(f["fi"], tuple(d[:4]), d[4], d[5], d[6]) for d in ds])
        events += [e for e in tr.close() if e.confirmed]
        ev = [{"sequence_id": e.sequence_id, "frame_boxes": dict(e.frame_boxes)} for e in events]
        m = match_events(ev, gt, MatchConfig())
        flags = (ys >= ty) | ((us >= tu) if tu is not None else False)
        return m, flags

    # 1. per-event table at the deployed setting
    m, _ = run(cfg.yolo_threshold)
    missed = set(m["missed"])
    rows = []
    for k, e in enumerate(gt):
        ii = [idx[(e["sequence_id"], fi)] for fi in sorted(e["frame_boxes"])]
        r = val[
            (val["sequence_id"] == e["sequence_id"])
            & val["frame_index"].between(e["start_frame"], e["end_frame"])
            & (val["binary_label"] == 1)
        ]
        areas = [(b[2] - b[0]) * (b[3] - b[1]) / (w * h) * 100 for b in e["frame_boxes"].values()]
        rows.append(
            {
                "event": k,
                "sequence_id": e["sequence_id"],
                "start": e["start_frame"],
                "end": e["end_frame"],
                "frames": len(ii),
                "type": ",".join(sorted(r["label_name"].unique())),
                "gt_box_area_pct_median": float(np.median(areas)),
                "yolo_max": float(ys[ii].max()),
                "yolo_frames_ge_thr": int((ys[ii] >= cfg.yolo_threshold).sum()),
                "unet_max": float(us[ii].max()),
                "caught": k not in missed,
            }
        )
    ev = pd.DataFrame(rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ev.to_csv(out / "val_events_detail.csv", index=False)
    say("per-event:\n" + ev.to_string(index=False))
    by = ev.groupby("type").agg(events=("event", "size"), caught=("caught", "sum"))
    say("by type:\n" + by.to_string())
    neg = np.sort(us[lab == 0])

    # 2. options
    opts = []

    def add(name, ty, tu=None, tracker=cfg.tracker, upix=0.5, umin=1):
        m, flags = run(ty, tu, tracker, upix, umin)
        opts.append(
            {
                "option": name,
                "yolo_thr": ty,
                "unet_thr": tu,
                "unet_pixel": upix if tu is not None else None,
                "unet_min_px": umin if tu is not None else None,
                "confirm_hits": tracker.confirm_hits,
                "events_caught": len(gt) - len(m["missed"]),
                "false_events": len(m["false_alarms"]),
                "false_events_per_hour": len(m["false_alarms"]) / hours,
                "frame_recall": float((flags & (lab == 1)).sum() / lab.sum()),
                "frame_fpr": float((flags & (lab == 0)).sum() / (lab == 0).sum()),
            }
        )

    two = TrackerConfig(**{**cfg.tracker.__dict__, "confirm_hits": 2})
    for ty in (0.60, 0.55, 0.5, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1):
        add("yolo_lower", ty)
    tus = sorted(
        {float(np.quantile(neg, 1 - q)) for q in (0.0, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02)}
        | {0.99, 0.995, 0.999}
    )
    for tu in tus:
        for upix, umin in ((0.5, 1), (0.72, 256), (0.95, 1024)):
            add("yolo_or_unet", cfg.yolo_threshold, tu, cfg.tracker, upix, umin)
            add("yolo_or_unet_2hits", cfg.yolo_threshold, tu, two, upix, umin)
        say(f"unet thr {tu:.5f} done")
    op = pd.DataFrame(opts)
    op.to_csv(out / "recall_options.csv", index=False)
    best = (
        op.sort_values(["events_caught", "false_events"], ascending=[False, True])
        .groupby("false_events")
        .head(1)
        .sort_values("false_events")
    )
    say("best by false events:\n" + best.to_string(index=False))
    (out / "recall_options_best.csv").write_text(best.to_csv(index=False))


if __name__ == "__main__":
    main()
