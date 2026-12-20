"""Render the README demo: the whole sealed test split replayed through the deployed pipeline.

Every clean test frame is run in camera order through the frozen setting (configs/deploy.yaml),
exactly as scripts/deployment/evaluate_on_test.py scores it, and drawn as one continuous video:
raw frame left; right, YOLOv8n boxes (yellow), U-Net outlines (severity colour), ground truth
(magenta) and a red bar while a confirmed alarm is open. A timeline under the frames marks the
ground-truth defects and the alarms, so a viewer can see where they are in the recording.

Writes an H.264 MP4 at the camera's 30 fps and a looping GIF of the first --gif-seconds at
--gif-fps (frames are subsampled, playback stays real time). Moving fabric texture defeats GIF
compression (5 fps at 480 px would be 173 MB for the 7.4-minute split), so the GIF is the MP4
scaled to 640 px, 32 colours, recompressed with gifsicle --lossy: 5 minutes at 10 fps is about
44 MB, under GitHub's 100 MB file limit.

  python scripts/deployment/render_demo.py --yolo artifacts/deploy/yolov8n.onnx \
      --unet artifacts/deploy/unet.onnx --data TSfabrics.zip --manifest data/manifest.parquet \
      --mp4 reports/deploy/video/demo_replay.mp4 --gif docs/assets/demo_heldout_5min.gif
"""

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from visioninspect.data.cleaning import relabel_conflicts
from visioninspect.data.constants import FPS
from visioninspect.data.frames import FrameStore
from visioninspect.evaluation.deployment import replay_pipeline, score_replay
from visioninspect.evaluation.events import ground_truth_events
from visioninspect.inference.pipeline import DeployConfig, load_pipeline
from visioninspect.postprocessing.overlays import inspection_frame
from visioninspect.utils import say

TIMELINE_H = 30


def split_frames(
    manifest: str, split_file: str, split: str, sequences: list[str] | None = None
) -> pd.DataFrame:
    """Frames of one split, or of the given sequences in the given order (any split).
    Accepts a manifest with a ``split`` column or a bare index."""
    df = pd.read_parquet(manifest)
    if "split" not in df.columns:
        groups = yaml.safe_load(Path(split_file).read_text())["groups"]
        df["split"] = df["group_id"].map({g: s for s, gs in groups.items() for g in gs})
    if "cleaned" not in df.columns:
        df = relabel_conflicts(df)
    if sequences:
        order = {s: i for i, s in enumerate(sequences)}
        df = df[df["sequence_id"].isin(order)]
        return df.assign(_r=df["sequence_id"].map(order)).sort_values(["_r", "frame_index"])
    df = df[df["split"] == split]
    # Sequences with defects first, so the demo opens on the interesting part.
    rank = df.groupby("sequence_id")["binary_label"].sum().rank(ascending=False, method="first")
    return df.assign(_r=df["sequence_id"].map(rank)).sort_values(["_r", "frame_index"])


def timeline(width: int, n: int, k: int, gt_marks, alarm_marks, label: str) -> np.ndarray:
    """Progress strip: grey track, magenta ground-truth defects, red alarms, white cursor."""
    bar = np.full((TIMELINE_H, width, 3), 24, np.uint8)
    x0, x1, y0, y1 = 150, width - 10, 10, 20
    cv2.rectangle(bar, (x0, y0), (x1, y1), (70, 70, 70), -1)

    def px(i):
        return x0 + int((x1 - x0) * i / max(n - 1, 1))

    for i in gt_marks:
        cv2.line(bar, (px(i), y0), (px(i), (y0 + y1) // 2), (255, 0, 255), 1)
    for i in alarm_marks:
        cv2.line(bar, (px(i), (y0 + y1) // 2), (px(i), y1), (0, 0, 230), 1)
    cv2.rectangle(bar, (x0, y0), (px(k), y1), (255, 255, 255), 1)
    cv2.line(bar, (px(k), 4), (px(k), TIMELINE_H - 4), (255, 255, 255), 2)
    cv2.putText(bar, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return bar


def compact_frame(full: np.ndarray, info: dict, alarm: bool, seq: str, fi: int) -> np.ndarray:
    """GIF layout: the annotated panel only, under a short status bar (fewer pixels per frame,
    so a minutes-long GIF stays small enough for a README)."""
    panel = full[36:, full.shape[1] // 2 :]
    bar = np.zeros((40, panel.shape[1], 3), np.uint8)
    if alarm:
        bar[:] = (0, 0, 200)
    txt = "ALARM  defect event confirmed" if alarm else f"YOLOv8n score {info['score']:.2f}"
    cv2.putText(bar, txt, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(
        bar, f"{seq} #{fi}", (panel.shape[1] - 270, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
        (200, 200, 200), 1, cv2.LINE_AA,
    )  # fmt: skip
    return np.vstack([bar, panel])


def mmss(i: int) -> str:
    s = int(i / FPS)
    return f"{s // 60}:{s % 60:02d}"


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--yolo", required=True)
    ap.add_argument("--unet")
    ap.add_argument("--data", required=True, help="TSfabrics.zip or the folder holding TSfabrics/")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--split-file", default="configs/split.yaml")
    ap.add_argument("--split", default="test")
    ap.add_argument(
        "--sequences",
        help="comma-separated sequences to replay in this order, from any split, instead of "
        "--split (e.g. the most defect-dense held-out recordings first)",
    )
    ap.add_argument("--deploy", default="configs/deploy.yaml")
    ap.add_argument("--mp4", required=True)
    ap.add_argument("--gif")
    ap.add_argument("--scale", type=float, default=0.5, help="MP4 scale of the 1600 px frame")
    ap.add_argument("--gif-fps", type=float, default=10)
    ap.add_argument(
        "--gif-layout",
        choices=["video", "panel"],
        default="video",
        help="video: the MP4 itself (raw | overlay); panel: annotated panel only",
    )
    ap.add_argument("--gif-width", type=int, default=640)
    ap.add_argument("--gif-colors", type=int, default=32)
    ap.add_argument("--gif-lossy", type=int, default=120, help="gifsicle --lossy level, 0: off")
    ap.add_argument("--gif-seconds", type=float, default=300, help="GIF length in seconds")
    ap.add_argument("--threads", type=int)
    ap.add_argument("--limit", type=int, help="first N frames only (smoke test)")
    a = ap.parse_args(argv)

    seqs = a.sequences.split(",") if a.sequences else None
    df = split_frames(a.manifest, a.split_file, a.split, seqs)
    split_of = dict(zip(df["sequence_id"], df["split"], strict=False))
    if a.limit:
        df = df.head(a.limit)
    store = FrameStore(a.data)
    pipe = load_pipeline(a.yolo, a.unet, DeployConfig.from_yaml(a.deploy), a.threads)
    minutes = len(df) / FPS / 60
    say(f"{a.split}: {len(df)} frames ({minutes:.1f} min), {df.sequence_id.nunique()} sequences")
    replay = replay_pipeline(pipe, df, store)
    score = score_replay(replay, ground_truth_events(df, store), df)
    alarm = set()
    for e in replay.events:
        c = replay.confirm_at.get(e.event_id, e.start_frame)
        alarm.update((e.sequence_id, f) for f in range(c, e.end_frame + 1))

    order = list(zip(df["sequence_id"], df["frame_index"].astype(int), strict=True))
    gt_marks = [k for k, key in enumerate(order) if replay.per_frame[key]["y"]]
    alarm_marks = [k for k, key in enumerate(order) if key in alarm]
    mp4 = Path(a.mp4)
    mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp()) / "raw.mp4"
    gif_dir = tmp.with_name("gif")
    gif_dir.mkdir()
    gif_step = max(round(FPS / a.gif_fps), 1)
    gif_frames = int(a.gif_seconds * FPS)
    vw = None
    for k, ((seq, fi), (_, r)) in enumerate(zip(order, df.iterrows(), strict=True)):
        img, defect, _ = store.sample(r)
        info, on = replay.per_frame[seq, fi], (seq, fi) in alarm
        label = f"{split_of[seq]} {seq}" if seqs else seq
        full = inspection_frame(img, info, defect, on, label, fi)
        clock = f"{mmss(k)} / {mmss(len(order))}"
        if a.gif_layout == "panel" and k < gif_frames and k % gif_step == 0:
            small = compact_frame(full, info, on, label, fi)
            small = np.vstack(
                [small, timeline(small.shape[1], len(order), k, gt_marks, alarm_marks, clock)]
            )
            small = cv2.resize(
                small,
                (a.gif_width, round(small.shape[0] * a.gif_width / small.shape[1])),
                interpolation=cv2.INTER_AREA,
            )
            cv2.imwrite(str(gif_dir / f"{k // gif_step:06d}.png"), small)
        fr = np.vstack([full, timeline(full.shape[1], len(order), k, gt_marks, alarm_marks, clock)])
        if a.scale != 1:
            fr = cv2.resize(fr, None, fx=a.scale, fy=a.scale, interpolation=cv2.INTER_AREA)
        if vw is None:
            vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), FPS, fr.shape[1::-1])
        vw.write(fr)
        if (k + 1) % 1000 == 0:
            say(f"rendered {k + 1}/{len(order)}")
    vw.release()
    ff = shutil.which("ffmpeg")
    if not ff:
        raise SystemExit("ffmpeg is needed for the H.264 MP4 and the GIF")
    run = ["ffmpeg", "-y", "-loglevel", "error"]
    subprocess.run(
        [*run, "-i", tmp, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "30"]
        + ["-preset", "slow", "-movflags", "+faststart", mp4],
        check=True,
    )
    out = {
        "split": a.split if not seqs else "mixed",
        "sequences": {s: split_of[s] for s in dict.fromkeys(df["sequence_id"])},
        "frames": len(order),
        "minutes": round(len(order) / FPS / 60, 2),
        "events_true": score["events_true"],
        "events_caught": score["events_caught"],
        "false_events": score["false_events"],
        "mp4": {"file": mp4.name, "mb": round(mp4.stat().st_size / 2**20, 1)},
    }
    if a.gif:
        gif = Path(a.gif)
        if a.gif_layout == "panel":
            src = ["-framerate", str(FPS / gif_step), "-i", str(gif_dir / "%06d.png")]
            vf = "null"
        else:  # the MP4 itself, subsampled and scaled
            src = ["-t", str(a.gif_seconds), "-i", str(mp4)]
            vf = f"fps={FPS / gif_step},scale={a.gif_width}:-1:flags=lanczos"
        pal = tmp.with_name("palette.png")
        subprocess.run(
            [*run, *src, "-vf", f"{vf},palettegen=max_colors={a.gif_colors}:stats_mode=diff", pal],
            check=True,
        )
        subprocess.run(
            [*run, *src, "-i", pal, "-lavfi"]
            + [f"{vf}[x];[x][1:v]paletteuse=dither=none:diff_mode=rectangle", "-loop", "0", gif],
            check=True,
        )
        if a.gif_lossy and shutil.which("gifsicle"):  # LZW-lossy recompression, ~3x smaller
            subprocess.run(
                ["gifsicle", "-O3", f"--lossy={a.gif_lossy}", "--batch", str(gif)], check=True
            )
        out["gif"] = {
            "file": gif.name,
            "seconds": a.gif_seconds,
            "fps": FPS / gif_step,
            "width": a.gif_width,
            "mb": round(gif.stat().st_size / 2**20, 1),
        }
    shutil.rmtree(tmp.parent)
    mp4.with_suffix(".json").write_text(json.dumps(out, indent=2))
    say(json.dumps(out))


if __name__ == "__main__":
    main()
