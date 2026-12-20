"""EfficientAD through Anomalib (spec page 4, M2.1), tested against anomalib 2.x.

The shared manifest is materialised as an Anomalib ``Folder`` dataset of letterboxed frames
(aspect preserved, zero padding), so Anomalib's own resize is the identity:

  <work>/train_normal/      normal training frames only (cutlines included), asserted
  <work>/val_normal/        validation normals
  <work>/val_abnormal/      validation defects
  <work>/val_masks/         defect masks for val_abnormal, same file names

EfficientAD's penalty term needs ImageNette (downloaded by Anomalib, ~1.5 GB) and its
pretrained teacher (downloaded from the Anomalib GitHub release). Smoke runs use a tiny
stand-in ImageFolder built from synthetic frames; never report smoke numbers.
Our own AUPRO is computed on the predicted maps so every model uses one metric
implementation.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from visioninspect.data.frames import FrameStore
from visioninspect.data.loaders import normal_only, stratified_normal_sample
from visioninspect.metrics.aupro import AUPROAccumulator
from visioninspect.metrics.ranking import auroc, average_precision
from visioninspect.mlops.provenance import environment
from visioninspect.postprocessing.localization import Letterbox


def materialise(
    manifest, store: FrameStore, work: Path, size, max_train=None, seed=42, n_quantile=1000
):
    work.mkdir(parents=True, exist_ok=True)
    fit = (
        stratified_normal_sample(manifest, max_train, seed) if max_train else normal_only(manifest)
    )
    assert fit["binary_label"].sum() == 0
    # EfficientAD's map-normalisation quantiles need normal images Anomalib calls "validation".
    # They come from training normals not used for fitting, never from our validation split
    # (whose 13k frames also exhausted GPU memory when Anomalib collected their maps).
    rest = normal_only(manifest).drop(fit.index, errors="ignore")
    if rest.empty:  # tiny fixtures fit on every normal frame; reuse some of them
        rest = fit
    quant = rest.sample(min(n_quantile, len(rest)), random_state=seed)
    val = manifest[manifest["split"] == "val"]
    dirs = {
        k: work / k
        for k in ("train_normal", "quantile_normal", "val_normal", "val_abnormal", "val_masks")
    }
    for d in dirs.values():
        d.mkdir(exist_ok=True)
    names = []

    def put(row, kind):
        img, defect, _ = store.sample(row)
        lb = Letterbox((img.shape[1], img.shape[0]), size)
        name = row["image_path"].replace("/", "__").rsplit(".", 1)[0] + ".png"
        cv2.imwrite(str(dirs[kind] / name), lb.apply(img))
        if kind == "val_abnormal":
            m = lb.apply(defect.astype(np.uint8) * 255, interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(str(dirs["val_masks"] / name), m)
        return name, lb.valid_mask()

    for _, r in fit.iterrows():
        put(r, "train_normal")
    for _, r in quant.iterrows():
        put(r, "quantile_normal")
    for _, r in val.iterrows():
        kind = "val_abnormal" if r["binary_label"] else "val_normal"
        name, valid = put(r, kind)
        names.append((name, kind, int(r["binary_label"]), r["image_path"], valid))
    return fit, val, names


def _fake_imagenet(work: Path, src: Path) -> Path:
    d = work / "imagenet_standin" / "class0"
    d.mkdir(parents=True, exist_ok=True)
    for i, p in enumerate(sorted(src.glob("*.png"))[:8]):
        img = cv2.imread(str(p))
        cv2.imwrite(str(d / f"{i}.png"), img)
    return d.parent


def train_anomalib(cfg: dict, manifest: pd.DataFrame, data_root, out_dir, smoke=False) -> dict:
    from anomalib.data import Folder, PredictDataset
    from anomalib.engine import Engine
    from anomalib.models import EfficientAd

    out = Path(out_dir)
    work = Path(os.environ.get("VI_SCRATCH", out)) / "efficientad_folder"
    size = (64, 64) if smoke else tuple(cfg.get("input_size", (256, 256)))
    store = FrameStore(data_root)
    fit, val, names = materialise(
        manifest,
        store,
        work,
        size,
        cfg.get("max_train_frames"),
        cfg.get("seed", 42),
        8 if smoke else cfg.get("quantile_frames", 1000),
    )
    imagenet = (
        _fake_imagenet(work, work / "train_normal")
        if smoke
        else Path(cfg.get("imagenet_dir") or work.parent / "imagenette")
    )
    dm = Folder(
        name="tsfabrics",
        root=work,
        normal_dir="train_normal",
        normal_test_dir="quantile_normal",
        train_batch_size=1,
        eval_batch_size=8,
        num_workers=0 if smoke else 4,
        val_split_mode="same_as_test",
        seed=cfg.get("seed", 42),
    )
    # Raw scores: no Anomalib evaluator (its "test" set is normal-only) and no post-processor
    # (min-max normalisation would clip and tie the highest scores). Thresholds are ours.
    model = EfficientAd(
        imagenet_dir=imagenet,
        model_size=cfg.get("model_size", "small"),
        visualizer=False,
        evaluator=False,
        post_processor=False,
    )
    steps = 20 if smoke else cfg.get("max_steps", 20000)
    engine = Engine(
        max_steps=steps,
        default_root_dir=out / "anomalib",
        logger=False,
        accelerator="auto",
        devices=1,
    )
    t0 = time.time()
    engine.fit(model=model, datamodule=dm)
    fit_s = time.time() - t0
    preds = []
    for kind in ("val_normal", "val_abnormal"):
        if any((work / kind).iterdir()):
            preds += engine.predict(
                model=model,
                dataset=PredictDataset(work / kind, image_size=size[::-1]),
                return_predictions=True,
            )

    by_name, scores = {}, {}
    for batch in preds:
        for path, score, amap in zip(
            batch.image_path, batch.pred_score, batch.anomaly_map, strict=True
        ):
            n = Path(path).name
            scores[n] = float(score)
            by_name[n] = amap.squeeze().cpu().numpy()
    maps = [by_name[n] for n, *_ in names if n in by_name]
    if not maps:
        raise RuntimeError("anomalib returned no predictions for the validation frames")
    lo, hi = float(min(m.min() for m in maps)), float(max(m.max() for m in maps))
    acc = AUPROAccumulator(lo, hi if hi > lo else lo + 1, 8192)
    y, s = [], []
    for n, kind, label, _, valid in names:
        if n not in by_name:
            continue
        m = by_name[n]
        if m.shape != valid.shape:
            # Anomalib's pre-processor works at its own resolution; bring maps back.
            m = cv2.resize(m.astype(np.float32), valid.shape[::-1], interpolation=cv2.INTER_LINEAR)
        truth = np.zeros(valid.shape, bool)
        if kind == "val_abnormal":
            truth = cv2.imread(str(work / "val_masks" / n), cv2.IMREAD_GRAYSCALE) > 127
        acc.update(m, truth, valid)
        y.append(label)
        s.append(scores[n])
    try:
        a5, a30 = acc.compute(0.05), acc.compute(0.30)
    except ValueError:
        a5 = a30 = None
    pd.DataFrame(
        {"image_path": [p for n, _, _, p, _ in names if n in by_name], "label": y, "image_score": s}
    ).to_parquet(out / "val_scores.parquet", index=False)
    summary = {
        "model": "efficient_ad",
        "fit_frames": len(fit),
        "val_frames": len(y),
        "fit_seconds": fit_s,
        "max_steps": steps,
        "val_auroc": auroc(y, s),
        "val_ap": average_precision(y, s),
        "val_aupro_5": a5,
        "val_aupro_30": a30,
        "note": "raw EfficientAD pred_score (no Anomalib post-processor); not a probability",
        "checkpoint_dir": str(out / "anomalib"),
        "environment": environment(),
        "config": cfg,
        "smoke_imagenet_standin": smoke,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    store.close()
    return summary
