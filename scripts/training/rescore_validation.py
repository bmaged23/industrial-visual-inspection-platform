"""Re-score a trained supervised model (best.pt) on the full validation split with the current
(cleaned) manifest and masks, and update val_scores.parquet and summary.json.

python scripts/training/rescore_validation.py --run runs/unet/seed42 --data TSfabrics.zip

Used when the annotation-cleaning rule (data/cleaning.py) was adopted after a training run
started. Training-time model selection is unchanged; only the reported validation numbers move.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from visioninspect.data.frames import FrameStore
from visioninspect.data.loaders import FrameDataset
from visioninspect.training.trainer import TrainConfig, build_model, evaluate


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--manifest", default="data/manifest.parquet")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    run = Path(a.run)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(run / "best.pt", map_location=device, weights_only=False)
    cfg = TrainConfig(**{**ck["config"], "pretrained": False})
    model = build_model(cfg).to(device)
    model.load_state_dict(ck["model"])
    val = pd.read_parquet(a.manifest)
    val = val[val["split"] == "val"]
    store = FrameStore(a.data)
    dl = DataLoader(
        FrameDataset(val, store, cfg.input_size, None, cfg.seed),
        a.batch_size,
        shuffle=False,
        num_workers=a.workers,
    )
    metrics, s = evaluate(model, dl, cfg, device, return_scores=True)
    pd.DataFrame(
        {
            "image_path": val["image_path"].to_numpy(),
            "label": val["binary_label"].to_numpy(),
            "image_score": s,
        }
    ).to_parquet(run / "val_scores.parquet", index=False)
    summary = json.loads((run / "summary.json").read_text())
    summary["before_cleaning"] = {k: summary.get(k) for k in metrics}
    summary.update(metrics, rescored_with_cleaned_annotations=True)
    (run / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
