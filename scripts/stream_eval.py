"""Event-level and robustness evaluation on ordered validation sequences (spec M3-M5).

python scripts/stream_eval.py --model unet --run runs/unet/seed42 --data TSfabrics.zip \
    --calibrate-pixel --corruptions moderate

1. (--calibrate-pixel) Freeze a pixel threshold on validation: every validation defect frame
   plus a fixed random sample of normal frames, maps at 1/4 resolution, max normal-pixel FPR
   1%. Merged into the model's entry in thresholds.yaml (image threshold kept).
2. Replay every validation sequence in frame order through Predictor + EventTracker, match the
   confirmed events one-to-one against candidate ground-truth events (consecutive defect
   frames, built from labels only) and write ``<run>/event_metrics.json`` for evaluate.py.
3. (--corruptions) Repeat step 2 under each corruption and write ``<run>/robustness.csv`` with
   frame AUROC/AP, AUPRO@5% (pixel models) and event recall/precision, plus the moderate gate
   check from configs/gates.yaml.

Models without a native map (resnet18) get one whole-frame box per positive frame and are
matched on time only (``temporal_only``). YOLO and EfficientAD are not supported by the
shared Predictor yet and are skipped with a message. The test split is never read.
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from visioninspect.calibration import load, pixel_threshold
from visioninspect.data.frames import FrameStore
from visioninspect.evaluation.events import (
    MatchConfig,
    false_events_per_minute,
    gt_frame_boxes,
    match_events,
)
from visioninspect.events import Detection, EventTracker, TrackerConfig, candidate_gt_events
from visioninspect.inference import Predictor, Thresholds, TorchBackend
from visioninspect.metrics.aupro import AUPROAccumulator
from visioninspect.metrics.ranking import auroc, average_precision
from visioninspect.robustness import LEVELS, Corruption, degradation_pp, moderate_gates

SUPPORTED = {"resnet18", "unet", "padim", "patchcore"}
CHECKPOINT = {
    "resnet18": "best.pt",
    "unet": "best.pt",
    "padim": "model.pt",
    "patchcore": "model.pt",
}


def corruption_list(spec: str) -> list[Corruption]:
    if not spec or spec == "none":
        return []
    if spec in ("mild", "moderate", "severe"):
        return [Corruption(n, spec) for n in LEVELS]
    if spec == "all":
        return [Corruption(n, lv) for n in LEVELS for lv in LEVELS[n]]
    out = []
    for item in spec.split(","):
        name, level = item.split(":")
        out.append(Corruption(name, level))
    return out


def merge_thresholds(path: Path, model: str, values: dict, evidence: str) -> None:
    doc = (yaml.safe_load(path.read_text()) if path.exists() else {}) or {}
    entry = (doc.setdefault("models", {}) or {}).get(model, {}) or {}
    entry.update(values)
    entry["pixel_evidence"] = evidence
    doc["models"][model] = entry
    path.write_text(yaml.safe_dump(doc, sort_keys=False))


def calibrate_pixel(pred, val, store, normals: int, seed: int) -> dict:
    defect = val[val["binary_label"] == 1]
    normal = val[val["binary_label"] == 0]
    normal = normal.sample(min(normals, len(normal)), random_state=seed)
    maps, masks = [], []
    for _, r in pd.concat([defect, normal]).iterrows():
        img, d, _ = store.sample(r)
        p = pred.predict(img)
        if p.pixel_map is None:
            return {"pixel": None, "status": "no pixel map"}
        size = (img.shape[1] // 4, img.shape[0] // 4)
        maps.append(cv2.resize(p.pixel_map.astype(np.float32), size, interpolation=cv2.INTER_AREA))
        masks.append(cv2.resize(d.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0)
    res = pixel_threshold(maps, masks)
    res["calibration_frames"] = {"defect": len(defect), "normal": len(normal)}
    return res


def whole_frame(p, shape, frame):
    h, w = shape
    return [Detection(frame, (0.0, 0.0, float(w), float(h)), p.image_score, "unknown")]


def replay(pred, val, store, corruption=None, map_range=None, fps=30.0):
    """One ordered pass over validation. Returns scores, AUPRO accumulator and events."""
    scores, labels = [], []
    acc = AUPROAccumulator(*map_range, 4096) if map_range else None
    events = []
    for seq, g in val.sort_values(["sequence_id", "frame_index"]).groupby("sequence_id"):
        tracker = EventTracker(seq, pred.model_version, pred.backend.name, TrackerConfig(fps=fps))
        for _, r in g.iterrows():
            img, d, _ = store.sample(r)
            fi = int(r["frame_index"])
            if corruption is not None:
                img = corruption.apply(img, seq, fi)
            p = pred.predict(img, f"{seq}/{fi:06d}")
            scores.append(p.image_score)
            labels.append(int(r["binary_label"]))
            if acc is not None and p.pixel_map is not None:
                acc.update(np.clip(p.pixel_map, *map_range), d)
            if p.image_label != 1:
                dets = []
            elif p.pixel_map is None:
                dets = whole_frame(p, img.shape, fi)
            else:
                dets = [
                    Detection(
                        fi,
                        (b["x1"], b["y1"], b["x2"], b["y2"]),
                        p.image_score,
                        b["severity"],
                        b.get("area_percent"),
                    )
                    for b in p.boxes
                ]
            tracker.update(fi, dets, p.timing_ms.get("total"))
        events += [e for e in tracker.close() if e.confirmed]
    return np.array(scores), np.array(labels), acc, events


def event_metrics(events, gt, frames, temporal_only):
    pred = [
        {"sequence_id": e.sequence_id, "frame_boxes": {int(k): v for k, v in e.frame_boxes.items()}}
        for e in events
    ]
    cfg = MatchConfig(iou_min=0.0) if temporal_only else MatchConfig()
    m = match_events(pred, gt, cfg)
    fe = false_events_per_minute(len(m["false_alarms"]), frames)
    return {
        "event_recall": m["recall"],
        "event_precision": m["precision"],
        "event_f1": m["f1"],
        "events_predicted": len(pred),
        "events_true": len(gt),
        "events_matched": len(m["pairs"]),
        **fe,
        "temporal_only": temporal_only,
        "match_iou_min": cfg.iou_min,
    }


def frame_metrics(scores, labels, acc):
    out = {
        "frame_auroc": auroc(labels, scores),
        "frame_auprc": average_precision(labels, scores),
        "aupro_5": None,
    }
    if acc is not None and acc.regions:
        out["aupro_5"] = acc.compute(0.05)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--manifest", default="data/manifest.parquet")
    ap.add_argument("--thresholds", default="configs/thresholds.yaml")
    ap.add_argument("--gates", default="configs/gates.yaml")
    ap.add_argument("--calibrate-pixel", action="store_true")
    ap.add_argument("--calibration-normals", type=int, default=400)
    ap.add_argument("--corruptions", default="none", help="none|mild|moderate|severe|all|n:l,...")
    ap.add_argument("--max-sequences", type=int, help="debug: only the first N val sequences")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    if a.model not in SUPPORTED:
        print(f"{a.model}: not supported by the shared Predictor yet, skipping")
        return
    run = Path(a.run)
    ckpt = run / CHECKPOINT[a.model]
    if not ckpt.exists():
        raise SystemExit(f"missing checkpoint {ckpt}")
    man = pd.read_parquet(a.manifest)
    val = man[man["split"] == "val"]
    if a.max_sequences:
        val = val[val["sequence_id"].isin(sorted(val["sequence_id"].unique())[: a.max_sequences])]
    store = FrameStore(a.data)
    backend = TorchBackend(a.model, ckpt, a.device)
    thr_path = Path(a.thresholds)
    t = load(thr_path, a.model) if thr_path.exists() else {}
    if t.get("image") is None:
        raise SystemExit(f"{a.model}: no frozen image threshold; run calibrate.py first")
    pred = Predictor(backend, a.model, Thresholds(t["image"], t.get("pixel")))
    has_map = a.model != "resnet18"
    if has_map and a.calibrate_pixel:
        res = calibrate_pixel(pred, val, store, a.calibration_normals, a.seed)
        print("pixel calibration:", res)
        if res.get("pixel") is not None:
            merge_thresholds(thr_path, a.model, res, f"stream_eval val, seed {a.seed}")
            pred.thr = Thresholds(t["image"], res["pixel"])
    if has_map and pred.thr.pixel is None:
        print("WARNING: no pixel threshold, so no boxes or events for this pixel model")
    map_range = None
    if has_map:  # AUPRO bins over the score range seen on a sample of validation frames
        smp = val.sample(min(64, len(val)), random_state=a.seed)
        vals = np.concatenate(
            [pred.predict(store.sample(r)[0]).pixel_map.ravel()[::97] for _, r in smp.iterrows()]
        )
        lo, hi = np.quantile(vals, [0.0, 0.99999])
        map_range = (float(lo), float(hi) if hi > lo else float(lo) + 1e-6)
    gt = candidate_gt_events(val)
    for e in gt:
        e["frame_boxes"] = gt_frame_boxes(val, store, e)
    gt = [e for e in gt if e["frame_boxes"]]

    rows = []
    conds = [None] + corruption_list(a.corruptions)
    for c in conds:
        t0 = time.time()
        scores, labels, acc, events = replay(pred, val, store, c, map_range)
        rec = {
            "condition": "clean" if c is None else f"{c.name}:{c.level}",
            "frames": int(len(labels)),
            **frame_metrics(scores, labels, acc),
            **event_metrics(events, gt, len(labels), not has_map),
            "wall_s": round(time.time() - t0, 1),
        }
        rows.append(rec)
        print(json.dumps(rec, default=str), flush=True)
        if c is None:
            keep = (
                "event_recall",
                "event_precision",
                "event_f1",
                "false_events_per_minute",
                "events_predicted",
                "events_true",
                "events_matched",
                "temporal_only",
            )
            (run / "event_metrics.json").write_text(
                json.dumps({k: rec[k] for k in keep}, indent=2, default=str)
            )
    if len(rows) > 1:
        gates = yaml.safe_load(Path(a.gates).read_text())
        clean = rows[0]
        for r in rows[1:]:
            r["recall_drop_pp"] = degradation_pp(clean["event_recall"], r["event_recall"])
            r["aupro_drop_pp"] = degradation_pp(clean["aupro_5"], r["aupro_5"])
            if r["condition"].endswith(":moderate"):
                g = moderate_gates(clean, r, gates)
                r.update({f"gate_{k}": v for k, v in g.items() if not k.endswith("_pp")})
        pd.DataFrame(rows).to_csv(run / "robustness.csv", index=False)


if __name__ == "__main__":
    main()
