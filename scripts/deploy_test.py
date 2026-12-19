"""Final check of the deployed pipeline on the sealed test split, plus demo videos.

The deployed setting (configs/deploy.yaml: YOLOv8n >= 0.60, tracker 3 hits in 10 frames, gap 10,
200 px, U-Net outlines on flagged frames) was picked on validation only. This script runs it
once, unchanged, over every clean test frame in order, and scores events with the same
matching as the validation sweep (scripts/threshold_sweep.py, scripts/deploy_build.py). Nothing
here is tuned on test.

It then renders demo MP4s for test sequences: raw frame left; right, YOLOv8n boxes (yellow),
U-Net outlines (severity colour), the ground-truth defect outline (magenta) and a red ALARM
banner while a confirmed event is open.

  python scripts/deploy_test.py --yolo artifacts/deploy/yolov8n.onnx \
      --unet artifacts/deploy/unet.onnx --data TSfabrics.zip --manifest data/manifest.parquet
"""

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from visioninspect.data.frames import FrameStore
from visioninspect.evaluation.events import MatchConfig, gt_frame_boxes, match_events
from visioninspect.inference.pipeline import DeployConfig, load_pipeline
from visioninspect.postprocessing.event_tracker import candidate_gt_events
from visioninspect.postprocessing.overlays import SEVERITY_BGR

FPS = 30.0


def say(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def replay(pipe, frames_df, store):
    """Every frame in order per sequence. Returns per-frame outputs and confirmed events with
    the frame each one confirmed on."""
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
        if k % 1000 == 0 or k == len(order):
            el = time.time() - t0
            say(
                f"replay {k}/{len(order)} frames, {k / el:.1f} fps incl. decode, "
                f"ETA {(len(order) - k) / (k / el) / 60:.1f} min"
            )
    events += [e for e in pipe.close(cur) if e.confirmed]
    return per_frame, events, confirm_at, np.array(lat), np.array(unet_lat)


def score(per_frame, events, confirm_at, gt, lat, unet_lat, frames_df) -> dict:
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
        "split": "test (clean)",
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
        "unet_ms_p50_on_flagged": float(np.percentile(unet_lat, 50)) if len(unet_lat) else None,
        "by_defect_type": {
            k: {"events": int(r["count"]), "caught": int(r["sum"])} for k, r in by_type.iterrows()
        },
        "per_sequence": per_seq,
        "events": gt_rows,
        "note": "setting frozen on validation; test read once; frames in order per sequence",
    }


def draw(gray, info, gt_mask, alarm, seq, fi):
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


def render(seq, frames_df, store, per_frame, alarm_frames, out: Path, scale: float) -> dict:
    rows = frames_df[frames_df["sequence_id"] == seq].sort_values("frame_index")
    tmp = out.with_suffix(".mp4v.mp4")
    vw = None
    for _, r in rows.iterrows():
        fi = int(r["frame_index"])
        img, defect, _ = store.sample(r)
        fr = draw(img, per_frame[seq, fi], defect, fi in alarm_frames, seq, fi)
        if scale != 1:
            fr = cv2.resize(fr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if vw is None:
            vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), FPS, fr.shape[1::-1])
        vw.write(fr)
    vw.release()
    if shutil.which("ffmpeg"):  # H.264 so browsers and phones can play it
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(tmp),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "28",
                "-preset",
                "veryfast",
                str(out),
            ],
            check=True,
        )
        tmp.unlink()
    else:
        tmp.rename(out)
    return {
        "sequence_id": seq,
        "frames": len(rows),
        "file": out.name,
        "mb": round(out.stat().st_size / 2**20, 1),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--yolo", required=True)
    ap.add_argument("--unet")
    ap.add_argument("--data", required=True)
    ap.add_argument("--manifest", default="data/manifest.parquet")
    ap.add_argument("--deploy", default="configs/deploy.yaml")
    ap.add_argument("--split", default="test")
    ap.add_argument("--reports", default="reports/deploy")
    ap.add_argument("--videos", type=int, default=2, help="render this many sequences (0: none)")
    ap.add_argument("--video-scale", type=float, default=0.6)
    ap.add_argument("--threads", type=int)
    ap.add_argument("--limit", type=int, help="first N frames only (smoke test)")
    a = ap.parse_args(argv)
    man = pd.read_parquet(a.manifest)
    df = man[man["split"] == a.split]
    if a.limit:
        df = df.sort_values(["sequence_id", "frame_index"]).head(a.limit)
    store = FrameStore(a.data)
    cfg = DeployConfig.from_yaml(a.deploy)
    pipe = load_pipeline(a.yolo, a.unet, cfg, a.threads)
    say(f"{a.split}: {len(df)} frames, {df['sequence_id'].nunique()} sequences, cfg {cfg}")
    gt = candidate_gt_events(df)
    for e in gt:
        e["frame_boxes"] = gt_frame_boxes(df, store, e)
    gt = [e for e in gt if e["frame_boxes"]]
    t = time.time()
    per_frame, events, confirm_at, lat, unet_lat = replay(pipe, df, store)
    rep = score(per_frame, events, confirm_at, gt, lat, unet_lat, df)
    rep["replay_minutes"] = (time.time() - t) / 60
    rep["deploy_config"] = json.loads(json.dumps(cfg.__dict__, default=lambda o: o.__dict__))
    say(
        f"{a.split}: {rep['events_caught']}/{rep['events_true']} events, "
        f"{rep['false_events']} false ({rep['false_events_per_hour']:.1f}/h)"
    )
    reports = Path(a.reports)
    reports.mkdir(parents=True, exist_ok=True)
    if a.videos:
        alarm_frames = {}
        for e in events:
            c = confirm_at.get(e.event_id, e.start_frame)
            alarm_frames.setdefault(e.sequence_id, set()).update(range(c, e.end_frame + 1))
        ranked = sorted(
            rep["per_sequence"].items(),
            key=lambda kv: (-kv[1]["events_true"], -kv[1]["events_caught"]),
        )
        vdir = reports / "video"
        vdir.mkdir(parents=True, exist_ok=True)
        vids = []
        for seq, _ in ranked[: a.videos]:
            say(f"rendering {seq}")
            out = vdir / f"demo_{seq}.mp4"
            vids.append(
                render(seq, df, store, per_frame, alarm_frames.get(seq, set()), out, a.video_scale)
            )
        rep["videos"] = vids
    from visioninspect.mlops.provenance import environment

    rep["environment"] = environment()
    name = f"{a.split}_replay.json" if not a.limit else f"{a.split}_replay_smoke.json"
    (reports / name).write_text(json.dumps(rep, indent=2, default=str))
    say(f"wrote {reports / name}")


if __name__ == "__main__":
    main()
