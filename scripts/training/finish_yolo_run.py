"""Finish a YOLOv8n run whose session ended after training but before scoring.

python scripts/training/finish_yolo_run.py --run runs/yolov8n/seed42 --data TSfabrics.zip
"""

import argparse
import json
import os
from pathlib import Path

import pandas as pd
import yaml

from visioninspect.data.frames import FrameStore
from visioninspect.models.yolo import score_yolo


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--manifest", default="data/manifest.parquet")
    ap.add_argument("--config", help="default: configs/models/<run model>.yaml")
    a = ap.parse_args(argv)
    out = Path(a.run).resolve()
    model = out.parent.name if out.name.startswith("seed") else "yolov8n"
    cfg = yaml.safe_load(Path(a.config or f"configs/models/{model}.yaml").read_text())
    store = FrameStore(a.data)
    scratch = Path(os.environ.get("VI_SCRATCH", out)) / "yolo_val"
    summary = score_yolo(
        cfg, pd.read_parquet(a.manifest), store, out, scratch, cfg.get("imgsz", 640), export=True
    )
    res = out / "train" / "results.csv"
    if res.exists():
        r = pd.read_csv(res)
        r.columns = [c.strip() for c in r.columns]
        summary["epochs_run"] = len(r)
        summary["best_epoch"] = int(r["metrics/mAP50(B)"].idxmax()) + 1
    summary["note_finish"] = "trained on GPU; validation scoring finished on CPU"
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    store.close()
    print(
        json.dumps(
            {k: summary[k] for k in summary if k not in ("environment", "config")},
            indent=2,
            default=str,
        )
    )


if __name__ == "__main__":
    main()
