"""Freeze image (and pixel) thresholds on validation for one model (spec M2.3).

python scripts/training/calibrate_thresholds.py --model padim --run runs/padim/seed42 --recall 0.95
"""

import argparse
from pathlib import Path

import pandas as pd

from visioninspect.training.calibration import freeze, image_threshold


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--recall", type=float, default=0.95)
    ap.add_argument("--thresholds", default="configs/thresholds.yaml")
    ap.add_argument("--manifest", default="data/manifest.parquet")
    a = ap.parse_args(argv)
    s = pd.read_parquet(Path(a.run) / "val_scores.parquet")
    if Path(a.manifest).exists():  # labels from the current (cleaned) manifest
        lab = pd.read_parquet(a.manifest).set_index("image_path")["binary_label"]
        s["label"] = s["image_path"].map(lab).to_numpy()
    res = image_threshold(s["label"], s["image_score"], a.recall)
    print(res)
    if res["image"] is not None:
        freeze(a.thresholds, a.model, res, str(Path(a.run) / "val_scores.parquet"))


if __name__ == "__main__":
    main()
