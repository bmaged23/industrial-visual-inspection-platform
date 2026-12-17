"""Freeze image (and pixel) thresholds on validation for one model (spec M2.3).

python scripts/calibrate.py --model padim --run runs/padim/seed42 --recall 0.95
"""

import argparse
from pathlib import Path

import pandas as pd

from visioninspect.calibration import freeze, image_threshold


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--recall", type=float, default=0.95)
    ap.add_argument("--thresholds", default="configs/thresholds.yaml")
    a = ap.parse_args(argv)
    s = pd.read_parquet(Path(a.run) / "val_scores.parquet")
    res = image_threshold(s["label"], s["image_score"], a.recall)
    print(res)
    if res["image"] is not None:
        freeze(a.thresholds, a.model, res, str(Path(a.run) / "val_scores.parquet"))


if __name__ == "__main__":
    main()
