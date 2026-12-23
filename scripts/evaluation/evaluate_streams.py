"""Event-level and robustness evaluation on ordered validation sequences (spec M3-M5).

python scripts/evaluation/evaluate_streams.py --model unet --run runs/unet/seed42 \
    --data TSfabrics.zip \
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

ResNet-18 has no map or boxes: it gets one whole-frame box per positive frame and is matched
on time only (``temporal_only``). YOLOv8n uses its own boxes (confidence >= the frozen image
threshold) and has no map, so no AUPRO. The test split is never read unless --split test.

Final report (--split test): every threshold, the AUPRO score range and the corruption seeds
are frozen from validation and only read here; --calibrate-pixel is refused. Outputs go to
``<run>/test_event_metrics.json``, ``<run>/test_robustness.csv``, ``<run>/test_metrics.json``
(clean metrics with sequence-bootstrap 95% intervals) and ``<run>/test_scores.parquet``.
"""

import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from visioninspect.data.frames import FrameStore
from visioninspect.evaluation.events import (
    MatchConfig,
    false_events_per_minute,
    ground_truth_events,
    match_events,
)
from visioninspect.evaluation.robustness import LEVELS, Corruption, degradation_pp, moderate_gates
from visioninspect.inference.backends import Predictor, Thresholds, load_backend
from visioninspect.metrics.aupro import AUPROAccumulator
from visioninspect.metrics.ranking import auroc, average_precision
from visioninspect.postprocessing.event_tracker import (
    Detection,
    EventTracker,
    TrackerConfig,
)
from visioninspect.training.calibration import load, pixel_threshold
from visioninspect.utils import say

YOLO = {
    "yolov8n",
    "yolo26n",
    "yolo26s",
    "yolo26m",
    "yolo26l",
    "yolov8n_r1",
    "yolov8n_r2",
    "yolov8n_r3",
} | {f"{m}_full{s}" for m in ("yolov8n", "yolo26n", "yolo26m") for s in ("", "_syn")}
SUPPORTED = {"resnet18", "unet", "padim", "patchcore", "efficient_ad"} | YOLO
NO_MAP = {"resnet18"} | YOLO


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


class Progress:
    """Flushed progress lines: frames done/total, rate, elapsed and ETA."""

    def __init__(self, tag, total, every=250):
        self.tag, self.total, self.every = tag, int(total), every
        self.t0 = time.time()
        self.done = 0

    def step(self, n=1):
        self.done += n
        if self.done % self.every == 0 or self.done == self.total:
            el = time.time() - self.t0
            rate = self.done / el if el else 0.0
            eta = (self.total - self.done) / rate if rate else float("nan")
            pct = 100 * self.done / max(self.total, 1)
            say(
                f"{self.tag}: {self.done}/{self.total} frames ({pct:.1f}%), "
                f"{rate:.2f} frames/s, elapsed {el / 60:.1f} min, ETA {eta / 60:.1f} min"
            )


def merge_thresholds(path: Path, model: str, values: dict, evidence: str | None) -> None:
    doc = (yaml.safe_load(path.read_text()) if path.exists() else {}) or {}
    entry = (doc.setdefault("models", {}) or {}).get(model, {}) or {}
    entry.update(values)
    if evidence:
        entry["pixel_evidence"] = evidence
    doc["models"][model] = entry
    path.write_text(yaml.safe_dump(doc, sort_keys=False))


def calibrate_pixel(pred, val, store, normals: int, seed: int) -> dict:
    defect = val[val["binary_label"] == 1]
    normal = val[val["binary_label"] == 0]
    normal = normal.sample(min(normals, len(normal)), random_state=seed)
    maps, masks = [], []
    rows = pd.concat([defect, normal])
    prog = Progress(
        f"pixel calibration ({len(defect)} defect + {len(normal)} normal val frames)",
        len(rows),
        every=50,
    )
    for _, r in rows.iterrows():
        prog.step()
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
            elif p.pixel_map is None and not p.boxes:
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


def _cname(c):
    return "clean" if c is None else f"{c.name}:{c.level}"


def _detections(p, img_shape, fi):
    if p.image_label != 1:
        return []
    if p.pixel_map is None and not p.boxes:
        return whole_frame(p, img_shape, fi)
    return [
        Detection(
            fi,
            (b["x1"], b["y1"], b["x2"], b["y2"]),
            p.image_score,
            b["severity"],
            b.get("area_percent"),
        )
        for b in p.boxes
    ]


def replay_multi(
    pred, ev, data, conds, map_range=None, fps=30.0, workers=4, chunk=32, tag="replay"
):
    """Same as calling replay() once per condition, in one pass: each frame is read once,
    its corrupted copies are made in background threads (one FrameStore per thread), and
    every condition keeps its own tracker, scores and AUPRO accumulator. The model still
    sees one frame at a time, in sequence order, so every prediction is the one replay()
    makes. Returns one (scores, labels, acc, events) per condition, in order."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    local = threading.local()

    def load(r):
        if not hasattr(local, "store"):
            local.store = FrameStore(data)
        img, d, _ = local.store.sample(r)
        seq, fi = r["sequence_id"], int(r["frame_index"])
        return img, d, [img if c is None else c.apply(img, seq, fi) for c in conds]

    k = len(conds)
    scores = [[] for _ in range(k)]
    labels = []
    accs = [AUPROAccumulator(*map_range, 4096) if map_range else None for _ in range(k)]
    events = [[] for _ in range(k)]
    order = ev.sort_values(["sequence_id", "frame_index"])
    rows = [r for _, r in order.iterrows()]
    trackers, cur = None, None
    nseq = order["sequence_id"].nunique()
    prog = Progress(f"{tag} [{', '.join(_cname(c) for c in conds)}]", len(rows))
    seq_no = 0
    with ThreadPoolExecutor(workers) as pool:
        nxt = [pool.submit(load, r) for r in rows[:chunk]]
        for start in range(0, len(rows), chunk):
            futs = nxt
            nxt = [pool.submit(load, r) for r in rows[start + chunk : start + 2 * chunk]]
            for r, f in zip(rows[start : start + chunk], futs, strict=True):
                img, d, imgs = f.result()
                seq, fi = r["sequence_id"], int(r["frame_index"])
                if seq != cur:
                    if trackers:
                        for i, t in enumerate(trackers):
                            events[i] += [e for e in t.close() if e.confirmed]
                    trackers = [
                        EventTracker(
                            seq, pred.model_version, pred.backend.name, TrackerConfig(fps=fps)
                        )
                        for _ in range(k)
                    ]
                    cur = seq
                    seq_no += 1
                    say(
                        f"{tag}: sequence {seq_no}/{nseq} {seq} "
                        f"({int((order['sequence_id'] == seq).sum())} frames)"
                    )
                labels.append(int(r["binary_label"]))
                for i, x in enumerate(imgs):
                    p = pred.predict(x, f"{seq}/{fi:06d}")
                    scores[i].append(p.image_score)
                    if accs[i] is not None and p.pixel_map is not None:
                        accs[i].update(np.clip(p.pixel_map, *map_range), d)
                    trackers[i].update(fi, _detections(p, x.shape, fi), p.timing_ms.get("total"))
                prog.step()
    if trackers:
        for i, t in enumerate(trackers):
            events[i] += [e for e in t.close() if e.confirmed]
    lab = np.array(labels)
    return [(np.array(scores[i]), lab, accs[i], events[i]) for i in range(k)]


def _shard_name(prefix, cond, i, n):
    return f"{prefix}{_cname(cond).replace(':', '_')}.fshard{i:03d}of{n:03d}.npz"


def score_frame_shard(pred, rows, data, cond, map_range, workers=2, tag="shard"):
    """Frame-level work for one condition on a slice of frames: image score, detections
    (exactly what replay feeds the tracker) and AUPRO bins. The tracker itself runs later,
    in frame order, in merge_frame_shards, so events are identical to an unsharded run."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    local = threading.local()

    def load(r):
        if not hasattr(local, "store"):
            local.store = FrameStore(data)
        img, d, _ = local.store.sample(r)
        x = img if cond is None else cond.apply(img, r["sequence_id"], int(r["frame_index"]))
        return x, d

    acc = AUPROAccumulator(*map_range, 4096) if map_range else None
    out = {"scores": [], "dets": [], "latency": []}
    prog = Progress(f"{tag} [{_cname(cond)}]", len(rows))
    with ThreadPoolExecutor(workers) as pool:
        for r, (x, d) in zip(rows, pool.map(load, rows), strict=True):
            seq, fi = r["sequence_id"], int(r["frame_index"])
            p = pred.predict(x, f"{seq}/{fi:06d}")
            out["scores"].append(p.image_score)
            if acc is not None and p.pixel_map is not None:
                acc.update(np.clip(p.pixel_map, *map_range), d)
            out["dets"].append(
                [
                    [e.box[0], e.box[1], e.box[2], e.box[3], e.score, e.severity, e.area_percent]
                    for e in _detections(p, x.shape, fi)
                ]
            )
            out["latency"].append(p.timing_ms.get("total"))
            prog.step()
    return out, acc


def merge_frame_shards(files, ev, map_range, model_version, backend_name, fps=30.0):
    """Combine frame shards of one condition: scores in (sequence, frame) order, AUPRO bins
    summed, and the event tracker replayed over the stored detections."""
    parts = [np.load(f, allow_pickle=False) for f in files]
    seq = np.concatenate([q["sequence_id"] for q in parts])
    fidx = np.concatenate([q["frame_index"] for q in parts])
    scores = np.concatenate([q["scores"] for q in parts])
    labels = np.concatenate([q["labels"] for q in parts])
    lat = np.concatenate([q["latency"] for q in parts])
    dets = [d for q in parts for d in json.loads(str(q["dets"]))]
    order = np.lexsort((fidx, seq))
    want = ev.sort_values(["sequence_id", "frame_index"])
    if len(order) != len(want) or not (
        np.array_equal(seq[order], want["sequence_id"].to_numpy().astype(str))
        and np.array_equal(fidx[order], want["frame_index"].to_numpy())
    ):
        raise SystemExit("frame shards do not cover the split exactly once")
    acc = None
    if map_range:
        acc = AUPROAccumulator(*map_range, 4096)
        for q in parts:
            acc.normal += q["acc_normal"]
            acc.region += q["acc_region"]
            acc.regions += int(q["acc_regions"])
    events, tracker, cur = [], None, None
    for i in order:
        if seq[i] != cur:
            if tracker:
                events += [e for e in tracker.close() if e.confirmed]
            tracker = EventTracker(str(seq[i]), model_version, backend_name, TrackerConfig(fps=fps))
            cur = seq[i]
        fi = int(fidx[i])
        ds = [Detection(fi, (b[0], b[1], b[2], b[3]), b[4], b[5], b[6]) for b in dets[i]]
        tracker.update(fi, ds, None if np.isnan(lat[i]) else float(lat[i]))
    if tracker:
        events += [e for e in tracker.close() if e.confirmed]
    return scores[order], labels[order], acc, events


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


def frame_metrics(scores, labels, acc, image_threshold=None):
    out = {
        "frame_auroc": auroc(labels, scores),
        "frame_auprc": average_precision(labels, scores),
        "aupro_5": None,
        "aupro_30": None,
    }
    if acc is not None and acc.regions:
        out["aupro_5"] = acc.compute(0.05)
        out["aupro_30"] = acc.compute(0.30)
    if image_threshold is not None and len(labels):
        pos = scores >= image_threshold
        tp = int((pos & (labels == 1)).sum())
        out["recall_at_threshold"] = tp / max(int((labels == 1).sum()), 1)
        out["precision_at_threshold"] = tp / int(pos.sum()) if pos.any() else None
        out["false_positive_rate_at_threshold"] = int((pos & (labels == 0)).sum()) / max(
            int((labels == 0).sum()), 1
        )
    return out


def sequence_bootstrap(scores, labels, seqs, n=1000, seed=42):
    """95% intervals for frame AUROC/AP, resampling whole sequences (frames within a
    sequence are not independent)."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(seqs)
    idx = {s: np.flatnonzero(seqs == s) for s in uniq}
    au, apv = [], []
    for _ in range(n):
        pick = np.concatenate([idx[s] for s in rng.choice(uniq, len(uniq), replace=True)])
        y, x = labels[pick], scores[pick]
        if 0 < y.sum() < len(y):
            au.append(auroc(y, x))
            apv.append(average_precision(y, x))
    q = lambda v: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))] if v else None  # noqa: E731
    return {"frame_auroc_ci95": q(au), "frame_auprc_ci95": q(apv), "bootstrap_resamples": len(au)}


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
    ap.add_argument("--max-sequences", type=int, help="debug: only the first N sequences")
    ap.add_argument("--max-frames", type=int, help="debug: only the first N frames per sequence")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument(
        "--only",
        help="comma list of conditions to run (clean, name:level); each is saved to "
        "<run>/conditions/ so separate jobs can run in parallel, then --assemble",
    )
    ap.add_argument("--assemble", action="store_true", help="build robustness csv from jobs")
    ap.add_argument("--calibrate-only", action="store_true", help="freeze pixel thr/range, exit")
    ap.add_argument("--frame-shard", help="i/n: score every n-th slice of frames, one condition")
    ap.add_argument("--merge-frame-shards", type=int, help="n: merge n frame shards per condition")
    ap.add_argument("--io-workers", type=int, default=4, help="threads reading/corrupting frames")
    ap.add_argument("--one-pass-per-condition", action="store_true", help="old path (slower)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    if a.model not in SUPPORTED:
        print(f"{a.model}: not supported by the shared Predictor yet, skipping")
        return
    run = Path(a.run)
    test = a.split == "test"
    if test and a.calibrate_pixel:
        raise SystemExit("--calibrate-pixel is validation-only; test reads frozen thresholds")
    prefix = "test_" if test else ""
    if a.assemble:
        assemble(run, prefix, a.gates)
        return
    man = pd.read_parquet(a.manifest)
    val = man[man["split"] == "val"]
    ev = man[man["split"] == a.split]
    if a.max_sequences:
        ev = ev[ev["sequence_id"].isin(sorted(ev["sequence_id"].unique())[: a.max_sequences])]
        if not test:
            val = ev
    if a.max_frames:
        ev = ev[
            ev["frame_index"]
            < ev.groupby("sequence_id")["frame_index"].transform("min") + a.max_frames
        ]
        if not test:
            val = ev
    store = FrameStore(a.data)
    thr_path = Path(a.thresholds)
    t = load(thr_path, a.model) if thr_path.exists() else {}
    if t.get("image") is None:
        raise SystemExit(f"{a.model}: no frozen image threshold; run calibrate.py first")
    if os.environ.get("OMP_NUM_THREADS"):  # some libraries (ultralytics) raise it on import
        import torch

        torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
        cv2.setNumThreads(int(os.environ["OMP_NUM_THREADS"]))
    if a.merge_frame_shards:  # no model needed: everything model-side is in the shards
        from types import SimpleNamespace

        backend = SimpleNamespace(name="pytorch", model_name=a.model)
    else:
        try:
            backend = load_backend(a.model, run, a.device)
        except FileNotFoundError as e:
            raise SystemExit(f"{a.model}: {e}") from e
    pred = Predictor(backend, a.model, Thresholds(t["image"], t.get("pixel")))
    if (a.frame_shard or a.merge_frame_shards) and a.model not in NO_MAP:
        if not t.get("aupro_range") or t.get("pixel") is None:
            raise SystemExit(f"{a.model}: sharding needs a frozen pixel threshold and AUPRO range")
    has_map = a.model not in NO_MAP
    if has_map and a.calibrate_pixel:
        res = calibrate_pixel(pred, val, store, a.calibration_normals, a.seed)
        print("pixel calibration:", res)
        if res.get("pixel") is not None:
            merge_thresholds(thr_path, a.model, res, f"stream_eval val, seed {a.seed}")
            pred.thr = Thresholds(t["image"], res["pixel"])
    if has_map and pred.thr.pixel is None and test:
        raise SystemExit(f"{a.model}: no frozen pixel threshold from validation")
    if has_map and pred.thr.pixel is None:
        print("WARNING: no pixel threshold, so no boxes or events for this pixel model")
    map_range = None
    if has_map and t.get("aupro_range"):  # frozen by the validation job
        map_range = tuple(float(v) for v in t["aupro_range"])
    elif has_map:  # AUPRO bins over the score range seen on a sample of validation frames
        smp = val.sample(min(64, len(val)), random_state=a.seed)
        vals = np.concatenate(
            [pred.predict(store.sample(r)[0]).pixel_map.ravel()[::97] for _, r in smp.iterrows()]
        )
        lo, hi = np.quantile(vals, [0.0, 0.99999])
        map_range = (float(lo), float(hi) if hi > lo else float(lo) + 1e-6)
        if not test and not a.max_sequences and not a.max_frames:
            merge_thresholds(thr_path, a.model, {"aupro_range": list(map_range)}, None)
    if a.calibrate_only:
        say(f"{a.model}: frozen pixel threshold {pred.thr.pixel}, AUPRO range {map_range}")
        return
    gt = ground_truth_events(ev, store)

    rows = []
    conds = [None] + corruption_list(a.corruptions)
    if a.only:
        want = [w.strip() for w in a.only.split(",")]
        name = lambda c: "clean" if c is None else f"{c.name}:{c.level}"  # noqa: E731
        conds = [c for c in conds if name(c) in want]
        conds += [Corruption(*w.split(":")) for w in want if w not in map(name, conds)]
    t_all = time.time()
    if a.frame_shard:
        i, n = (int(v) for v in a.frame_shard.split("/"))
        if len(conds) != 1:
            raise SystemExit("--frame-shard takes exactly one condition (--only)")
        order = ev.sort_values(["sequence_id", "frame_index"])
        part = np.array_split(np.arange(len(order)), n)[i]
        rows = [r for _, r in order.iloc[part].iterrows()]
        say(f"{a.model} {a.split}: frame shard {i}/{n}, {len(rows)} of {len(order)} frames")
        out, acc = score_frame_shard(
            pred, rows, a.data, conds[0], map_range, a.io_workers, f"{a.model} {a.split} {i}/{n}"
        )
        dest = run / "conditions" / _shard_name(prefix, conds[0], i, n)
        dest.parent.mkdir(exist_ok=True)
        sub = order.iloc[part]
        np.savez(
            dest,
            sequence_id=sub["sequence_id"].to_numpy().astype(str),
            frame_index=sub["frame_index"].to_numpy(),
            labels=sub["binary_label"].to_numpy().astype(int),
            scores=np.array(out["scores"], float),
            latency=np.array([np.nan if v is None else v for v in out["latency"]], float),
            dets=np.array(json.dumps(out["dets"])),
            acc_normal=acc.normal if acc is not None else np.zeros(0),
            acc_region=acc.region if acc is not None else np.zeros(0),
            acc_regions=np.array(acc.regions if acc is not None else 0),
        )
        say(f"wrote {dest} after {time.time() - t_all:.0f}s")
        return
    if a.merge_frame_shards:
        n = a.merge_frame_shards
        results = []
        for c in conds:
            files = [run / "conditions" / _shard_name(prefix, c, i, n) for i in range(n)]
            missing = [f.name for f in files if not f.exists()]
            if missing:
                raise SystemExit(f"missing shards for {_cname(c)}: {missing}")
            say(f"{a.model} {a.split}: merging {n} shards of {_cname(c)}")
            results.append(merge_frame_shards(files, ev, map_range, pred.model_version, "pytorch"))
    elif a.one_pass_per_condition:
        results = None
    else:
        say(
            f"{a.model} {a.split}: {len(ev)} frames in {ev['sequence_id'].nunique()} sequences, "
            f"conditions {[_cname(c) for c in conds]}, device {a.device}, "
            f"image thr {pred.thr.image}, pixel thr {pred.thr.pixel}"
        )
        results = replay_multi(
            pred, ev, a.data, conds, map_range, workers=a.io_workers, tag=f"{a.model} {a.split}"
        )
        print(
            f"one pass over {len(ev)} frames x {len(conds)} conditions: {time.time() - t_all:.0f}s",
            flush=True,
        )
    for ci, c in enumerate(conds):
        t0 = time.time()
        if results is None:
            scores, labels, acc, events = replay(pred, ev, store, c, map_range)
        else:
            scores, labels, acc, events = results[ci]
        rec = {
            "split": a.split,
            "condition": "clean" if c is None else f"{c.name}:{c.level}",
            "frames": int(len(labels)),
            **frame_metrics(scores, labels, acc, t["image"]),
            **event_metrics(events, gt, len(labels), a.model == "resnet18"),
            "wall_s": round(time.time() - t0, 1),
        }
        rows.append(rec)
        if a.only:
            out = run / "conditions"
            out.mkdir(exist_ok=True)
            fname = f"{prefix}{rec['condition'].replace(':', '_')}.json"
            (out / fname).write_text(json.dumps(rec, indent=2, default=str))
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
            (run / f"{prefix}event_metrics.json").write_text(
                json.dumps({k: rec[k] for k in keep}, indent=2, default=str)
            )
            if test:
                order = ev.sort_values(["sequence_id", "frame_index"])
                seqs = order["sequence_id"].to_numpy()
                pd.DataFrame(
                    {
                        "image_path": order["image_path"].to_numpy(),
                        "sequence_id": seqs,
                        "score": scores,
                        "label": labels,
                    }
                ).to_parquet(run / "test_scores.parquet", index=False)
                full = {
                    "model": a.model,
                    "split": "test",
                    "frozen_from": "validation",
                    "image_threshold": t["image"],
                    "pixel_threshold": pred.thr.pixel,
                    "aupro_score_range_from_val": map_range,
                    **{k: v for k, v in rec.items() if k != "wall_s"},
                    **sequence_bootstrap(scores, labels, seqs, seed=a.seed),
                }
                (run / "test_metrics.json").write_text(json.dumps(full, indent=2, default=str))
    if len(rows) > 1 and rows[0]["condition"] == "clean":
        write_robustness(rows, run / f"{prefix}robustness.csv", a.gates)


def write_robustness(rows, path, gates_path):
    gates = yaml.safe_load(Path(gates_path).read_text())
    clean = rows[0]
    for r in rows[1:]:
        r["recall_drop_pp"] = degradation_pp(clean["event_recall"], r["event_recall"])
        r["aupro_drop_pp"] = degradation_pp(clean["aupro_5"], r["aupro_5"])
        if r["condition"].endswith(":moderate"):
            g = moderate_gates(clean, r, gates)
            r.update({f"gate_{k}": v for k, v in g.items() if not k.endswith("_pp")})
    pd.DataFrame(rows).to_csv(path, index=False)


def assemble(run: Path, prefix: str, gates_path):
    """Robustness csv from the per-condition files of parallel --only jobs, clean first and
    the corruptions in LEVELS order (the order one job would have written)."""
    d = run / "conditions"
    recs = {}
    for f in sorted(d.glob(f"{prefix}*.json")) if d.exists() else []:
        if not prefix and f.name.startswith("test_"):
            continue
        r = json.loads(f.read_text())
        recs[r["condition"]] = r
    if "clean" not in recs:
        raise SystemExit(f"{run}: no clean condition to assemble against")
    order = ["clean"] + [f"{n}:{lv}" for n in LEVELS for lv in LEVELS[n]]
    rows = [recs[k] for k in order if k in recs]
    write_robustness(rows, run / f"{prefix}robustness.csv", gates_path)
    print(f"assembled {len(rows)} conditions into {run / f'{prefix}robustness.csv'}")


if __name__ == "__main__":
    main()
