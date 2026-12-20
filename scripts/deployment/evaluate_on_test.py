"""Final check of the deployed pipeline on the sealed test split, plus demo videos.

The deployed setting (configs/deploy.yaml: YOLOv8n >= 0.60, tracker 3 hits in 10 frames, gap 10,
200 px, U-Net outlines on flagged frames) was picked on validation only. This script runs it
once, unchanged, over every clean test frame in order, and scores events with the same
matching as the validation sweep (scripts/evaluation/sweep_alarm_thresholds.py and
scripts/deployment/build_deployment.py). Nothing here is tuned on test.

It then renders demo MP4s for test sequences: raw frame left; right, YOLOv8n boxes (yellow),
U-Net outlines (severity colour), the ground-truth defect outline (magenta) and a red ALARM
banner while a confirmed event is open.

  python scripts/deployment/evaluate_on_test.py --yolo artifacts/deploy/yolov8n.onnx \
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

from visioninspect.data.constants import FPS
from visioninspect.data.frames import FrameStore
from visioninspect.evaluation.deployment import replay_pipeline, score_replay
from visioninspect.evaluation.events import ground_truth_events
from visioninspect.inference.pipeline import DeployConfig, load_pipeline
from visioninspect.postprocessing.overlays import SEVERITY_BGR
from visioninspect.utils import say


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
    gt = ground_truth_events(df, store)
    t = time.time()
    replay = replay_pipeline(pipe, df, store)
    per_frame, events, confirm_at = replay.per_frame, replay.events, replay.confirm_at
    rep = {"split": f"{a.split} (clean)", **score_replay(replay, gt, df)}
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
