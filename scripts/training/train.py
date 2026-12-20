"""Train one model on the frozen split (spec M1.4, M2.2).

  python scripts/training/train.py --model resnet18 --data TSfabrics.zip \
      --manifest data/manifest.parquet
  python scripts/training/train.py --model unet --smoke          # synthetic archive, tiny, CPU
  python scripts/training/train.py --model resnet18 --overfit 2  # overfit two training batches

Supervised: resnet18, unet (this repo), yolov8n (Ultralytics).
Anomaly (normal-only): padim, patchcore (this repo, see models/anomaly.py), efficient_ad
(Anomalib, needs the anomaly extra). Outputs go to runs/<model>/<seed>/.
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import pandas as pd
import yaml

SUPERVISED = {"resnet18", "unet"}
ANOMALY = {"padim", "patchcore"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", required=True)
    ap.add_argument("--config", help="defaults to configs/models/<model>.yaml")
    ap.add_argument("--data", help="TSfabrics.zip or the directory containing TSfabrics/")
    ap.add_argument("--manifest", default="data/manifest.parquet")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--smoke", action="store_true", help="synthetic data, tiny model run")
    ap.add_argument("--overfit", type=int, default=0, help="overfit N training batches")
    ap.add_argument("--max-train-frames", type=int)
    ap.add_argument("--max-val-frames", type=int)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args(argv)

    model = "efficient_ad" if a.model == "efficientad" else a.model
    cfg_path = Path(a.config or f"configs/models/{a.model}.yaml")
    cfg = yaml.safe_load(cfg_path.read_text())
    cfg["seed"] = a.seed
    if a.epochs:
        cfg["epochs"] = a.epochs
    if a.no_pretrained:
        cfg["pretrained"] = False
    for k in ("max_train_frames", "max_val_frames"):
        if getattr(a, k) is not None:
            cfg[k] = getattr(a, k)
    out = Path(a.out) / model / f"seed{a.seed}"

    if a.smoke:
        from visioninspect.data.synthetic import synthetic_manifest

        tmp = Path(tempfile.mkdtemp(prefix="vi_smoke_"))
        data, manifest = synthetic_manifest(tmp / "synthetic.zip")
        cfg.update(
            pretrained=False,
            epochs=min(cfg.get("epochs", 2), 2),
            batch_size=4,
            input_size=[64, 64],
            num_workers=0,
        )
        out = Path(a.out) / "smoke" / model
    else:
        if not a.data:
            ap.error("--data is required unless --smoke")
        data, manifest = a.data, pd.read_parquet(a.manifest)

    if model in SUPERVISED:
        from visioninspect.training.trainer import TrainConfig, train

        tc = TrainConfig.from_dict({**cfg, "overfit_batches": a.overfit})
        summary = train(tc, manifest, data, out, resume=a.resume)
    elif model in ANOMALY:
        from visioninspect.models.anomaly import fit_anomaly

        summary = fit_anomaly(cfg, manifest, data, out, smoke=a.smoke)
    elif model.startswith("yolo"):
        from visioninspect.models.yolo import train_yolo

        summary = train_yolo(cfg, manifest, data, out, smoke=a.smoke, resume=a.resume)
    elif model == "efficient_ad":
        from visioninspect.models.anomalib_adapter import train_anomalib

        summary = train_anomalib(cfg, manifest, data, out, smoke=a.smoke)
    else:
        ap.error(f"unknown model {a.model}")
    print(
        json.dumps(
            {k: summary[k] for k in summary if k not in ("history", "environment")},
            indent=2,
            default=str,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
