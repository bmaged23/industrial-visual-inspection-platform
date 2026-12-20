"""Replay a real sequence (or a video file / camera) through the full pipeline (spec M6.3).

  python scripts/deployment/replay_video.py --model unet --checkpoint runs/unet/seed42/best.pt \
      --data TSfabrics.zip --manifest data/manifest.parquet --sequence T1_S164_I36_1 \
      --out reports/video/T1_S164_I36_1.mp4 --pace 30
  python scripts/deployment/replay_video.py --model unet --checkpoint ... --source clip.mp4 \
      --out out.mp4

Writes the MP4, an events JSONL next to it and a run summary JSON.
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from visioninspect.data.frames import FrameStore
from visioninspect.inference.backends import Predictor, Thresholds, TorchBackend, load_backend
from visioninspect.inference.video_replay import capture_frames, run, sequence_frames
from visioninspect.postprocessing.event_tracker import TrackerConfig
from visioninspect.training.calibration import load


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", required=True)
    ap.add_argument("--checkpoint", help="checkpoint file (or give --run)")
    ap.add_argument("--run", help="training run directory; picks the right backend")
    ap.add_argument("--thresholds", default="configs/thresholds.yaml")
    ap.add_argument("--data")
    ap.add_argument("--manifest")
    ap.add_argument("--sequence")
    ap.add_argument("--source", help="video file path or camera index")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pace", type=float, help="replay at this FPS (real time)")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    t = load(a.thresholds, a.model) if Path(a.thresholds).exists() else {}
    if t.get("image") is None:
        print("WARNING: no frozen thresholds for this model; no events will be emitted")
    if not (a.run or a.checkpoint):
        ap.error("give --checkpoint or --run")
    backend = (
        load_backend(a.model, a.run, a.device)
        if a.run
        else TorchBackend(a.model, a.checkpoint, a.device)
    )
    pred = Predictor(
        backend,
        a.model,
        Thresholds(t.get("image"), t.get("pixel")),
    )
    if a.sequence:
        frames = sequence_frames(pd.read_parquet(a.manifest), FrameStore(a.data), a.sequence)
        seq = a.sequence
    else:
        src = int(a.source) if a.source and a.source.isdigit() else a.source
        frames, seq = capture_frames(src), str(a.source)
    out = Path(a.out)
    stats, events = run(
        frames,
        pred,
        seq,
        out,
        out.with_suffix(".events.jsonl"),
        a.pace,
        TrackerConfig(fps=a.pace or 30.0),
    )
    rec = {
        "source": seq,
        "continuous_source": bool(a.sequence),
        "stats": stats,
        "confirmed_events": [asdict(e) for e in events],
    }
    out.with_suffix(".summary.json").write_text(json.dumps(rec, indent=2, default=str))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
