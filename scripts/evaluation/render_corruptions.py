"""Write corrupted copies of validation frames for inspection (spec M5.1-M5.2).

  python scripts/evaluation/render_corruptions.py --data TSfabrics.zip \
      --manifest data/manifest.parquet \
      --out reports/robustness/examples --limit 4
Writes before/after PNGs and the exact parameters used, per condition.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from visioninspect.data.frames import FrameStore
from visioninspect.evaluation.robustness import all_conditions


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", default="reports/robustness/examples")
    ap.add_argument("--limit", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args(argv)
    df = pd.read_parquet(a.manifest)
    val = df[df["split"] == "val"]
    pick = pd.concat(
        [
            val[val.binary_label == 1].head(a.limit // 2),
            val[val.binary_label == 0].head(a.limit - a.limit // 2),
        ]
    )
    store = FrameStore(a.data)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = []
    for _, r in pick.iterrows():
        img = store.image(r["image_path"])
        stem = r["image_path"].replace("/", "__").rsplit(".", 1)[0]
        for c in all_conditions(a.seed):
            tag = f"{c.name}{'_dir2' if c.second_direction else ''}_{c.level}"
            cv2.imwrite(
                str(out / f"{stem}__{tag}.png"),
                np.hstack([img, c.apply(img, r["sequence_id"], r["frame_index"])]),
            )
            log.append(
                {
                    "image": r["image_path"],
                    **c.params(r["sequence_id"]),
                    "second_direction": c.second_direction,
                }
            )
    (out / "params.json").write_text(json.dumps(log, indent=2))
    print(f"wrote {len(log)} examples to {out}")


if __name__ == "__main__":
    main()
