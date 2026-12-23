"""Would PaDiM help as a second check beside the deployed YOLOv8n? Validation only, CPU.

Uses saved outputs only (nothing is retrained or rescored):
  * YOLOv8n per-frame boxes from the threshold sweep (phase-1 json shards),
  * PaDiM per-frame image scores (runs/padim/seed42/val_scores.parquet).

YOLOv8n runs at its deployed setting (0.60, tracker 3 hits in 10 frames, gap 10, 200 px)
and is matched with the usual rule (box IoU >= 0.3). PaDiM has no boxes here, so a flagged
frame counts as a whole-frame detection through the same tracker, and its events are matched
by time overlap only. For each PaDiM threshold it reports which ground-truth events PaDiM
catches that YOLO misses (with their defect type), and PaDiM's false events per hour.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from visioninspect.data.constants import FPS
from visioninspect.data.frames import FrameStore
from visioninspect.evaluation.events import MatchConfig, ground_truth_events, match_events
from visioninspect.postprocessing.event_tracker import TrackerConfig
from visioninspect.postprocessing.localization import severity
from visioninspect.utils import say

DEPLOYED = {"threshold": 0.60, "hits": 3, "window": 10, "gap": 10, "px": 200}
FPR_GRID = [0.2, 0.1, 0.05, 0.03, 0.02, 0.01, 0.005, 0.002, 0.001, 0.0005, 0.0]


def main(argv=None):
    import importlib.util

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--manifest", default="data/manifest.parquet")
    ap.add_argument("--yolo", required=True, help="comma-separated phase-1 shards, in order")
    ap.add_argument("--padim", required=True, help="PaDiM val_scores.parquet")
    ap.add_argument("--out", default="reports/padim_assist")
    a = ap.parse_args(argv)

    spec = importlib.util.spec_from_file_location(
        "sweep", Path(__file__).with_name("sweep_alarm_thresholds.py")
    )
    sw = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sw)

    man = pd.read_parquet(a.manifest)
    val = man[man["split"] == "val"]
    store = FrameStore(a.data)
    gt = ground_truth_events(val, store)
    gt_type = []
    for e in gt:
        rows = val[
            (val["sequence_id"] == e["sequence_id"])
            & val["frame_index"].between(min(e["frame_boxes"]), max(e["frame_boxes"]))
            & (val["binary_label"] == 1)
        ]
        gt_type.append(rows["label_name"].mode().iloc[0] if len(rows) else "?")
    y = [f for p in a.yolo.split(",") for f in json.loads(Path(p).read_text())["frames"]]
    hours = len(y) / FPS / 3600
    h, w = store.sample(val.iloc[0])[0].shape[:2]
    cfg = TrackerConfig(
        fps=FPS,
        confirm_hits=DEPLOYED["hits"],
        confirm_window=DEPLOYED["window"],
        max_gap=DEPLOYED["gap"],
        centroid_max_px=DEPLOYED["px"],
    )

    t = DEPLOYED["threshold"]
    ys = np.array([f["score"] for f in y])

    def ybox(i):
        out = []
        for x1, y1, x2, y2, c in y[i]["boxes"]:
            if c >= t:
                pct = 100.0 * max(x2 - x1, 0) * max(y2 - y1, 0) / (w * h)
                out.append((x1, y1, x2, y2, c, severity(pct) + "_estimate", pct))
        return out

    yev = sw.replay(y, lambda i: ys[i] >= t, ybox, cfg)
    ym = match_events(yev, gt, MatchConfig())
    ycaught = {c for _, c in ym["pairs"]}
    say(f"YOLOv8n deployed: {len(ycaught)}/{len(gt)} events, {len(ym['false_alarms'])} false")

    pdm = pd.read_parquet(a.padim)
    key = {p: i for i, p in enumerate(pdm["image_path"])}
    order = val.set_index(["sequence_id", "frame_index"])["image_path"]
    ps = np.array([pdm["image_score"].iloc[key[order[(f["seq"], f["fi"])]]] for f in y])
    lab = np.array([f["y"] for f in y])
    neg = np.sort(ps[lab == 0])
    full = (0.0, 0.0, float(w), float(h))
    rows = []
    for q in FPR_GRID:
        pt = float(np.quantile(neg, 1 - q)) + (1e-9 if q == 0 else 0)
        pev = sw.replay(
            y, lambda i, pt=pt: ps[i] >= pt, lambda i: [(*full, ps[i], "n/a", 100.0)], cfg
        )
        pm = match_events(pev, gt, MatchConfig(iou_min=0.0))
        pcaught = {c for _, c in pm["pairs"]}
        extra = sorted(pcaught - ycaught)
        rows.append(
            {
                "padim_threshold": pt,
                "padim_frame_fpr_target": q,
                "padim_frame_recall": float((ps[lab == 1] >= pt).mean()),
                "padim_events_caught": len(pcaught),
                "padim_false_events": len(pm["false_alarms"]),
                "padim_false_per_hour": len(pm["false_alarms"]) / hours,
                "extra_events_vs_yolo": len(extra),
                "extra_event_types": ";".join(gt_type[c] for c in extra),
                "combined_events": len(ycaught | pcaught),
                "combined_false_per_hour_max": (len(ym["false_alarms"]) + len(pm["false_alarms"]))
                / hours,
            }
        )
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "padim_assist.csv", index=False)
    missed = [
        {"event": gt[c]["event_id"], "type": gt_type[c], "frames": len(gt[c]["frame_boxes"])}
        for c in range(len(gt))
        if c not in ycaught
    ]
    meta = {
        "val_hours": hours,
        "events": len(gt),
        "event_types": pd.Series(gt_type).value_counts().to_dict(),
        "yolo_deployed": {
            **DEPLOYED,
            "events_caught": len(ycaught),
            "false_events": len(ym["false_alarms"]),
            "false_per_hour": len(ym["false_alarms"]) / hours,
            "missed": missed,
        },
        "padim_matching": "time overlap (no boxes saved for PaDiM)",
    }
    (out / "padim_assist.json").write_text(json.dumps(meta, indent=2))
    say(df.to_string(index=False))
    say(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
