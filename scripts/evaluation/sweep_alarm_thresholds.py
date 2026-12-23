"""Re-pick deployment thresholds on validation against a false-alarm budget (never test).

Phase 1 (``--phase score``, one model per process): run YOLOv8n or U-Net once over every
validation frame and keep what any threshold needs: the image score, YOLO's boxes (confidence
>= 0.01, top 20) and U-Net's regions at a few pixel thresholds (top 30 by area).

Phase 2 (``--phase sweep``): replay the event tracker for every setting of three pipelines and
report frame recall / false-positive rate and event recall / false events per hour:

  yolo         YOLOv8n flags a frame (max box confidence >= t); its own boxes localize.
  yolo+unet    YOLOv8n flags the frame; U-Net regions (pixel threshold p, regions >= a px)
               localize it, YOLO's boxes if U-Net finds none.
  unet         U-Net alone (max pixel probability >= t), its regions localize.

For each budget (false events per hour) it picks the setting with the highest event recall,
then frame recall. Validation is ~7.5 minutes of video, so one false event is ~8 per hour:
budgets below that mean zero false events on validation.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from visioninspect.data.constants import FPS
from visioninspect.data.frames import FrameStore
from visioninspect.evaluation.events import MatchConfig, ground_truth_events, match_events
from visioninspect.postprocessing.event_tracker import (
    Detection,
    EventTracker,
    TrackerConfig,
)
from visioninspect.postprocessing.localization import severity
from visioninspect.postprocessing.regions import PostprocessConfig, localize
from visioninspect.utils import say

PIXEL_THRESHOLDS = [0.5, 0.72, 0.85, 0.95]  # 0.72 is U-Net's frozen calibration value
MIN_REGION_PX = [1, 256, 1024]
BUDGETS = [1, 5, 20, 60]
FPR_GRID = [0.5, 0.3, 0.2, 0.1, 0.05, 0.03, 0.02, 0.01, 0.005, 0.002, 0.001, 0.0005, 0.0]


def score(a, val, out):
    import os

    import torch

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    from visioninspect.inference.backends import Predictor, Thresholds, load_backend

    store = FrameStore(a.data)
    backend = load_backend(a.model, a.run, a.device)
    pred = Predictor(backend, a.model, Thresholds(None, None))
    frames = []
    t0 = time.time()
    order = val.sort_values(["sequence_id", "frame_index"])
    if a.shard:
        i, n = (int(v) for v in a.shard.split("/"))
        order = order.iloc[np.array_split(np.arange(len(order)), n)[i]]
        say(f"{a.model}: shard {i}/{n}, {len(order)} frames")
    for k, (_, r) in enumerate(order.iterrows(), 1):
        img = store.sample(r)[0]
        rec = {"seq": r["sequence_id"], "fi": int(r["frame_index"]), "y": int(r["binary_label"])}
        if a.model.startswith("yolo"):
            s, _, boxes = backend(img)
            boxes = sorted((b for b in boxes if b[1] >= 0.01), key=lambda b: -b[1])[:20]
            rec["score"] = float(s)
            rec["boxes"] = [[*map(float, b), float(c)] for b, c in boxes]
        else:
            p = pred.predict(img)
            rec["score"] = float(p.image_score)
            regs = {}
            for t in PIXEL_THRESHOLDS:
                loc = localize(p.pixel_map, PostprocessConfig(t))
                rs = sorted(loc.regions, key=lambda g: -g.area_px)[:30]
                regs[str(t)] = [
                    [*map(float, g.box), int(g.area_px), float(g.area_percent)] for g in rs
                ]
            rec["regions"] = regs
        frames.append(rec)
        if k % 500 == 0 or k == len(order):
            el = time.time() - t0
            eta = (len(order) - k) / (k / el) / 60
            say(f"{a.model}: {k}/{len(order)} frames, {k / el:.2f} fps, ETA {eta:.1f} min")
    Path(out).write_text(json.dumps({"model": a.model, "frames": frames}))
    say(f"wrote {out}")


def replay(frames, flag, dets_of, cfg=None):
    """Tracker over frames in order. flag(i) -> bool; dets_of(i) -> detection tuples
    (x1, y1, x2, y2, score, severity, area_percent)."""
    events, tracker, cur = [], None, None
    for i, f in enumerate(frames):
        if f["seq"] != cur:
            if tracker:
                events += [e for e in tracker.close() if e.confirmed]
            tracker = EventTracker(f["seq"], "sweep", "sweep", cfg or TrackerConfig(fps=FPS))
            cur = f["seq"]
        ds = []
        if flag(i):
            ds = [Detection(f["fi"], tuple(d[:4]), d[4], d[5], d[6]) for d in dets_of(i)]
        tracker.update(f["fi"], ds, None)
    if tracker:
        events += [e for e in tracker.close() if e.confirmed]
    return [
        {"sequence_id": e.sequence_id, "frame_boxes": {int(k): v for k, v in e.frame_boxes.items()}}
        for e in events
    ]


def sweep(a, val):
    store = FrameStore(a.data)
    gt = ground_truth_events(val, store)

    def load(spec):  # one file, or comma-separated shard files in shard order
        return [f for p in spec.split(",") for f in json.loads(Path(p).read_text())["frames"]]

    y = load(a.yolo)
    if a.unet:
        u = load(a.unet)
    else:  # YOLO-only sweep: U-Net never fires, so the yolo+unet rows equal yolo
        empty = {str(t): [] for t in PIXEL_THRESHOLDS}
        u = [{**{k: f[k] for k in ("seq", "fi", "y")}, "score": 0.0, "regions": empty} for f in y]
    want = [
        (r["sequence_id"], int(r["frame_index"]))
        for _, r in val.sort_values(["sequence_id", "frame_index"]).iterrows()
    ]
    if [(f["seq"], f["fi"]) for f in y] != want:
        raise SystemExit("YOLO scores do not cover the validation split exactly once, in order")
    assert [(f["seq"], f["fi"]) for f in y] == [(f["seq"], f["fi"]) for f in u]
    lab = np.array([f["y"] for f in y])
    hours = len(y) / FPS / 3600
    ys, us = np.array([f["score"] for f in y]), np.array([f["score"] for f in u])
    h, w = store.sample(val.iloc[0])[0].shape[:2]

    def grid(scores):
        neg = np.sort(scores[lab == 0])
        ts = {float(np.quantile(neg, 1 - q)) + (1e-9 if q == 0 else 0) for q in FPR_GRID}
        return sorted(ts | {round(v, 2) for v in np.arange(0.05, 0.96, 0.05)})

    def ybox(i, t):
        out = []
        for x1, y1, x2, y2, c in y[i]["boxes"]:
            if c >= t:
                pct = 100.0 * max(x2 - x1, 0) * max(y2 - y1, 0) / (w * h)
                out.append((x1, y1, x2, y2, c, severity(pct) + "_estimate", pct))
        return out

    def ureg(i, p, amin, score):
        out = []
        for x, yy, bw, bh, area, pct in u[i]["regions"][str(p)]:
            if area >= amin:
                out.append((x, yy, x + bw, yy + bh, score, severity(pct), pct))
        return out

    rows = []

    def record(pipe, t, p, amin, flags, ev, extra=None):
        m = match_events(ev, gt, MatchConfig())
        # Diagnostics: time overlap only (any box), and GT events with >= 1 flagged frame.
        mt = match_events(ev, gt, MatchConfig(iou_min=0.0))
        flagged = {(f["seq"], f["fi"]) for f, k in zip(y, flags, strict=True) if k}
        hit = sum(any((e["sequence_id"], fi) in flagged for fi in e["frame_boxes"]) for e in gt)
        tp = int((flags & (lab == 1)).sum())
        rows.append(
            {
                **(extra or {}),
                "pipeline": pipe,
                "image_threshold": t,
                "pixel_threshold": p,
                "min_region_px": amin,
                "frame_recall": tp / max(int(lab.sum()), 1),
                "frame_fpr": int((flags & (lab == 0)).sum()) / max(int((lab == 0).sum()), 1),
                "frame_precision": tp / int(flags.sum()) if flags.any() else None,
                "event_recall": m["recall"],
                "event_precision": m["precision"],
                "events_predicted": len(ev),
                "events_true": len(gt),
                "false_events": len(m["false_alarms"]),
                "false_events_per_hour": len(m["false_alarms"]) / hours,
                "event_recall_time": mt["recall"],
                "false_events_time_per_hour": len(mt["false_alarms"]) / hours,
                "events_any_frame_flagged": hit / max(len(gt), 1),
            }
        )

    t0 = time.time()
    if a.tracker_grid:
        tracker_sweep(a, y, ys, grid, ybox, ureg, record, rows, t0)
        return
    for t in grid(ys):
        flags = ys >= t
        ev = replay(y, lambda i, f=flags: f[i], lambda i, t=t: ybox(i, t))
        record("yolo", t, None, None, flags, ev)
        for p in PIXEL_THRESHOLDS:
            for amin in MIN_REGION_PX:
                ev = replay(
                    y,
                    lambda i, f=flags: f[i],
                    lambda i, t=t, p=p, m=amin: ureg(i, p, m, ys[i]) or ybox(i, t),
                )
                record("yolo+unet", t, p, amin, flags, ev)
        say(f"yolo threshold {t:.4f} done ({time.time() - t0:.0f}s)")
    for t in grid(us):
        flags = us >= t
        for p in PIXEL_THRESHOLDS:
            for amin in MIN_REGION_PX:
                ev = replay(u, lambda i, f=flags: f[i], lambda i, p=p, m=amin: ureg(i, p, m, us[i]))
                record("unet", t, p, amin, flags, ev)
        say(f"unet threshold {t:.4f} done ({time.time() - t0:.0f}s)")
    df = pd.DataFrame(rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "threshold_sweep.csv", index=False)
    picks = []
    for pipe in ("yolo", "yolo+unet", "unet"):
        d = df[df["pipeline"] == pipe]
        for b in BUDGETS:
            ok = d[d["false_events_per_hour"] <= b]
            if ok.empty:
                picks.append({"pipeline": pipe, "budget_per_hour": b, "feasible": False})
                continue
            best = ok.sort_values(
                ["event_recall", "frame_recall", "frame_fpr"], ascending=[False, False, True]
            ).iloc[0]
            picks.append({"budget_per_hour": b, "feasible": True, **best.to_dict()})
    pk = pd.DataFrame(picks)
    pk.to_csv(out / "threshold_picks.csv", index=False)
    # Same picks if an event counts as caught on time overlap alone (box position ignored).
    tpicks = []
    for pipe in ("yolo", "yolo+unet", "unet"):
        d = df[df["pipeline"] == pipe]
        for b in BUDGETS:
            ok = d[d["false_events_time_per_hour"] <= b]
            if ok.empty:
                tpicks.append({"pipeline": pipe, "budget_per_hour": b, "feasible": False})
                continue
            best = ok.sort_values(
                ["event_recall_time", "frame_recall", "frame_fpr"], ascending=[False, False, True]
            ).iloc[0]
            tpicks.append({"budget_per_hour": b, "feasible": True, **best.to_dict()})
    pd.DataFrame(tpicks).to_csv(out / "threshold_picks_time_overlap.csv", index=False)
    meta = {
        "split": "val",
        "frames": len(y),
        "minutes": len(y) / FPS / 60,
        "one_false_event_per_hour": 1 / hours,
        "true_events": len(gt),
        "defect_frames": int(lab.sum()),
    }
    (out / "threshold_sweep_meta.json").write_text(json.dumps(meta, indent=2))
    (out / "thresholds_deploy.yaml").write_text(
        yaml.safe_dump(
            {
                "note": "picked on validation only; budget = false events per hour",
                "picks": [
                    {k: (None if pd.isna(v) else v) for k, v in r.items()}
                    for r in pk.to_dict("records")
                ],
            },
            sort_keys=False,
        )
    )
    say(f"sweep done: {len(df)} settings, meta {meta}")


# (confirm_hits, confirm_window, max_gap, centroid_max_px); the first is the current default.
TRACKER_GRID = [
    (2, 3, 3, 80.0),
    (1, 1, 3, 80.0),
    (2, 5, 3, 80.0),
    (2, 10, 10, 80.0),
    (2, 5, 5, 200.0),
    (2, 10, 10, 200.0),
    (3, 10, 10, 200.0),
    (1, 1, 10, 200.0),
]


def tracker_sweep(a, y, ys, grid, ybox, ureg, record, rows, t0):
    """Event-tracker settings x YOLO thresholds (>= 0.2), YOLO alone and YOLO + U-Net regions
    (pixel 0.95, regions >= 1024 px). Validation only; writes tracker_sweep.csv/_picks.csv."""
    for hits, win, gap, cmax in TRACKER_GRID:
        cfg = TrackerConfig(
            fps=FPS, confirm_hits=hits, confirm_window=win, max_gap=gap, centroid_max_px=cmax
        )
        extra = {"confirm_hits": hits, "confirm_window": win, "max_gap": gap, "centroid_px": cmax}
        for t in [t for t in grid(ys) if t >= 0.2]:
            flags = ys >= t
            ev = replay(y, lambda i, f=flags: f[i], lambda i, t=t: ybox(i, t), cfg)
            record("yolo", t, None, None, flags, ev, extra)
            ev = replay(
                y,
                lambda i, f=flags: f[i],
                lambda i, t=t: ureg(i, 0.95, 1024, ys[i]) or ybox(i, t),
                cfg,
            )
            record("yolo+unet", t, 0.95, 1024, flags, ev, extra)
        say(f"tracker {extra} done ({time.time() - t0:.0f}s)")
    df = pd.DataFrame(rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "tracker_sweep.csv", index=False)
    picks = []
    for pipe in ("yolo", "yolo+unet"):
        d = df[df["pipeline"] == pipe]
        for b in BUDGETS:
            ok = d[d["false_events_per_hour"] <= b]
            if ok.empty:
                picks.append({"pipeline": pipe, "budget_per_hour": b, "feasible": False})
                continue
            best = ok.sort_values(
                ["event_recall", "frame_recall", "frame_fpr"], ascending=[False, False, True]
            ).iloc[0]
            picks.append({"budget_per_hour": b, "feasible": True, **best.to_dict()})
    pd.DataFrame(picks).to_csv(out / "tracker_picks.csv", index=False)
    say(f"tracker sweep done: {len(df)} settings")


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--phase", choices=["score", "sweep"], required=True)
    ap.add_argument("--model", help="yolov8n (or a YOLO recipe variant) or unet")
    ap.add_argument("--run")
    ap.add_argument("--data", required=True)
    ap.add_argument("--manifest", default="data/manifest.parquet")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--yolo", help="phase-1 output for YOLOv8n")
    ap.add_argument("--unet", help="phase-1 output for U-Net")
    ap.add_argument("--out", default="reports/thresholds")
    ap.add_argument("--shard", help="i/n: score the i-th of n contiguous slices of frames")
    ap.add_argument(
        "--tracker-grid", action="store_true", help="sweep event-tracker settings instead"
    )
    ap.add_argument("--max-frames", type=int, help="debug: first N frames per sequence")
    a = ap.parse_args(argv)
    man = pd.read_parquet(a.manifest)
    val = man[man["split"] == "val"]  # the test split is never read here
    if a.max_frames:
        first = val.groupby("sequence_id")["frame_index"].transform("min")
        val = val[val["frame_index"] < first + a.max_frames]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    if a.phase == "score":
        tag = f"_{a.shard.replace('/', 'of')}" if a.shard else ""
        score(a, val, Path(a.out) / f"sweep_{a.model}{tag}.json")
    else:
        sweep(a, val)


if __name__ == "__main__":
    main()
