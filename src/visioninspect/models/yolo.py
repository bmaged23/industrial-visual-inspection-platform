"""YOLOv8n defect detector through Ultralytics (spec page 3).

Boxes are derived from 8-connected components of the true defect mask; cutline masks are
never used as boxes, so cutline-only frames are background images. The image score is the
maximum box confidence (0 when there is no box). Box-only detection has no native pixel
map, so YOLO is a baseline in the weighted ranking (spec M4.3).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from visioninspect.data.frames import FrameStore
from visioninspect.metrics.ranking import auroc, average_precision
from visioninspect.mlops.provenance import environment
from visioninspect.postprocessing.localization import yolo_labels


def subsample_train(manifest: pd.DataFrame, n: int | None, seed: int = 42) -> pd.DataFrame:
    """Keep every defect training frame and a seeded random subset of background frames.

    Validation rows are untouched, so validation metrics stay comparable across models.
    """
    if not n:
        return manifest
    tr = manifest[manifest["split"] == "train"]
    pos, neg = tr[tr["binary_label"] == 1], tr[tr["binary_label"] == 0]
    keep_neg = neg.sample(min(len(neg), max(0, n - len(pos))), random_state=seed)
    return pd.concat([manifest[manifest["split"] != "train"], pos, keep_neg])


def export_yolo(
    manifest: pd.DataFrame, store: FrameStore, root: Path, splits=("train", "val")
) -> Path:
    """Write images/<split>/*.png and labels/<split>/*.txt plus data.yaml. Test is excluded."""
    for split in splits:
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
        for _, row in manifest[manifest["split"] == split].iterrows():
            img, defect, _ = store.sample(row)
            name = row["image_path"].replace("/", "__").rsplit(".", 1)[0]
            cv2.imwrite(str(root / "images" / split / f"{name}.png"), img)
            rows = yolo_labels(defect)
            (root / "labels" / split / f"{name}.txt").write_text(
                "".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in rows)
            )
    data = {
        "path": str(root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {0: "defect"},
    }
    (root / "data.yaml").write_text(yaml.safe_dump(data))
    return root / "data.yaml"


def image_scores(model, paths, imgsz: int, conf: float = 0.001, chunk: int = 256) -> np.ndarray:
    """Max box confidence per image, predicted in chunks to keep host memory bounded."""
    out = []
    paths = [str(p) for p in paths]
    for i in range(0, len(paths), chunk):
        for r in model.predict(paths[i : i + chunk], imgsz=imgsz, conf=conf, verbose=False):
            c = r.boxes.conf.cpu().numpy() if r.boxes is not None and len(r.boxes) else []
            out.append(float(np.max(c)) if len(c) else 0.0)
    return np.array(out)


YOLO_MODELS = ("yolov8n", "yolo26n", "yolo26s", "yolo26m", "yolo26l")


def is_yolo(model: str) -> bool:
    """Ultralytics detectors (box output, no pixel map)."""
    return model in YOLO_MODELS


def train_yolo(
    cfg: dict, manifest: pd.DataFrame, data_root, out_dir, smoke=False, resume=False
) -> dict:
    from ultralytics import YOLO

    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    store = FrameStore(data_root)
    # The exported frames are large; VI_SCRATCH keeps them out of saved notebook outputs.
    scratch = Path(os.environ.get("VI_SCRATCH", out)) / "yolo_data"
    train_manifest = subsample_train(manifest, cfg.get("max_train_frames"), cfg.get("seed", 42))
    data_yaml = export_yolo(train_manifest, store, scratch)
    imgsz = 64 if smoke else cfg.get("imgsz", 640)
    last = out / "train" / "weights" / "last.pt"
    t0 = time.time()
    if resume and last.exists():
        # Continue an interrupted run with its saved optimizer and LR schedule (same recipe).
        # The dataset folder is rebuilt identically above (same seeded subsample).
        import torch

        ck = torch.load(last, map_location="cpu", weights_only=False)
        ck_args = ck.get("train_args") or {}
        if ck_args.get("data") != str(data_yaml):
            ck_args["data"] = str(data_yaml)
            ck["train_args"] = ck_args
            torch.save(ck, last)
        YOLO(str(last)).train(resume=True, workers=0 if smoke else 4)
    else:
        model = YOLO(cfg.get("weights", "yolov8n.pt"))
        model.train(
            data=str(data_yaml),
            imgsz=imgsz,
            epochs=1 if smoke else cfg.get("epochs", 50),
            patience=cfg.get("patience", 10),
            batch=4 if smoke else cfg.get("batch_size", 16),
            seed=cfg.get("seed", 42),
            deterministic=True,
            project=str(out),
            name="train",
            exist_ok=True,
            workers=0 if smoke else 4,
            plots=not smoke,
            verbose=False,
            single_cls=True,
        )
    wall = time.time() - t0
    summary = score_yolo(cfg, manifest, store, out, scratch, imgsz)
    summary.update(wall_time_s=wall, train_frames=int((train_manifest["split"] == "train").sum()))
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    store.close()
    return summary


def score_yolo(cfg, manifest, store, out: Path, scratch: Path, imgsz: int, export=False) -> dict:
    """Validation box metrics and frame scores of ``out/train/weights/best.pt``.

    ``export=True`` re-exports the validation frames first (used when a GPU session ended
    after training but before scoring, so scoring can finish on a CPU kernel).
    """
    from ultralytics import YOLO

    if export:
        data_yaml = export_yolo(manifest, store, scratch, splits=("val",))
        d = yaml.safe_load(data_yaml.read_text())
        d["train"] = d["val"]  # ultralytics requires the key; nothing is trained here
        data_yaml.write_text(yaml.safe_dump(d))
    else:
        data_yaml = scratch / "data.yaml"
    best = out / "train" / "weights" / "best.pt"
    workers = 2
    val_metrics = YOLO(str(best)).val(
        data=str(data_yaml),
        imgsz=imgsz,
        split="val",
        batch=16,
        workers=workers,
        verbose=False,
        plots=False,
    )
    val = manifest[manifest["split"] == "val"]
    paths = [
        scratch / "images" / "val" / (p.replace("/", "__").rsplit(".", 1)[0] + ".png")
        for p in val["image_path"]
    ]
    s = image_scores(YOLO(str(best)), paths, imgsz)
    y = val["binary_label"].to_numpy()
    pd.DataFrame(
        {"image_path": val["image_path"].to_numpy(), "label": y, "image_score": s}
    ).to_parquet(out / "val_scores.parquet", index=False)
    return {
        "model": cfg.get("model", "yolov8n"),
        "best": str(best),
        "box_map50": float(val_metrics.box.map50),
        "box_map50_95": float(val_metrics.box.map),
        "val_auroc": auroc(y, s),
        "val_ap": average_precision(y, s),
        "val_aupro_5": None,
        "note": "box-only: no native pixel map, AUPRO not defined",
        "environment": environment(),
        "config": cfg,
    }
