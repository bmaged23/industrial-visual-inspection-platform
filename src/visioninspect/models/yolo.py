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
import zlib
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


def degrade(img: np.ndarray, key: str, fraction: float, seed: int = 42) -> np.ndarray:
    """Seeded offline augmentation for a training frame: with probability ``fraction`` (fixed
    per frame name), either horizontal motion blur or Gaussian noise. Training only."""
    rng = np.random.default_rng([seed, *key.encode()[-48:]])
    if fraction <= 0 or rng.random() >= fraction:
        return img
    if rng.random() < 0.5:
        k = int(rng.integers(5, 16))
        kernel = np.zeros((k, k), np.float32)
        kernel[k // 2, :] = 1.0 / k
        return cv2.filter2D(img, -1, kernel)
    noise = rng.normal(0, rng.uniform(5, 15), img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def export_yolo(
    manifest: pd.DataFrame,
    store: FrameStore,
    root: Path,
    splits=("train", "val"),
    degrade_fraction: float = 0.0,
    seed: int = 42,
    classes: list[str] | None = None,
    synthetic: dict[str, int] | None = None,
    repeat: dict[str, int] | None = None,
    epoch_val_normals: int | None = None,
) -> Path:
    """Write images/<split>/*.png and labels/<split>/*.txt plus data.yaml. Test is excluded.

    Training-only options (val is never changed):
    ``degrade_fraction`` blurs or adds noise to that share of training frames.
    ``synthetic`` {type: n} paints n synthetic defects of that type onto distinct, seeded
    normal training frames (extra files; the clean originals stay).
    ``repeat`` {type: k} writes k extra copies of each real training frame of that type.
    ``epoch_val_normals`` makes the per-epoch validation (best.pt selection) use every val
    defect frame plus that many seeded val normals, to save time; data_full.yaml keeps the
    whole val set for the final scoring.
    """
    rng_pick = np.random.default_rng(seed)

    def write(split, name, img, defect, cid):
        cv2.imwrite(str(root / "images" / split / f"{name}.png"), img)
        rows = yolo_labels(defect, cid)
        (root / "labels" / split / f"{name}.txt").write_text(
            "".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in rows)
        )

    for split in splits:
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
        for _, row in manifest[manifest["split"] == split].iterrows():
            img, defect, _ = store.sample(row)
            name = row["image_path"].replace("/", "__").rsplit(".", 1)[0]
            if split == "train" and degrade_fraction:
                img = degrade(img, name, degrade_fraction, seed)
            name_ = row.get("label_name")
            cid = classes.index(name_) if classes and name_ in classes else 0
            write(split, name, img, defect, cid)
            if split == "train" and repeat and name_ in repeat:
                for k in range(int(repeat[name_])):
                    # each copy gets its own degradation draw
                    src, _, _ = store.sample(row)
                    rn = f"{name}__rep{k}"
                    if degrade_fraction:
                        src = degrade(src, rn, degrade_fraction, seed)
                    write(split, rn, src, defect, cid)
        if split == "train" and synthetic:
            from visioninspect.data.synthetic_defects import add_defect

            tr = manifest[(manifest["split"] == "train") & (manifest["binary_label"] == 0)]
            need = sum(int(n) for n in synthetic.values())
            picks = tr.iloc[rng_pick.permutation(len(tr))[: min(need, len(tr))]]
            i = 0
            for kind, n in synthetic.items():
                cid = classes.index(kind) if classes and kind in classes else 0
                for _, row in picks.iloc[i : i + int(n)].iterrows():
                    img, _, _ = store.sample(row)
                    base = row["image_path"].replace("/", "__").rsplit(".", 1)[0]
                    rng = np.random.default_rng([seed, zlib.crc32(f"{base}|{kind}".encode())])
                    syn, mask = add_defect(img, kind, rng)
                    write(split, f"{base}__syn_{kind}", syn, mask, cid)
                i += int(n)
    data = {
        "path": str(root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": dict(enumerate(classes)) if classes else {0: "defect"},
    }
    (root / "data_full.yaml").write_text(yaml.safe_dump(data))
    if epoch_val_normals is not None and "val" in splits:
        val = manifest[manifest["split"] == "val"]
        normals = val[val["binary_label"] == 0]
        keep = pd.concat(
            [
                val[val["binary_label"] == 1],
                normals.sample(min(epoch_val_normals, len(normals)), random_state=seed),
            ]
        )
        lst = root / "val_epoch.txt"
        lst.write_text(
            "".join(
                str((root / "images" / "val" / p.replace("/", "__").rsplit(".", 1)[0]).resolve())
                + ".png\n"
                for p in keep["image_path"]
            )
        )
        data = {**data, "val": str(lst)}
    (root / "data.yaml").write_text(yaml.safe_dump(data))
    return root / "data.yaml"


def image_scores(
    model, paths, imgsz: int, conf: float = 0.001, chunk: int = 256, with_class: bool = False
):
    """Max box confidence per image (and, with ``with_class``, the class of that box, -1 when
    there is none), predicted in chunks to keep host memory bounded."""
    out, cls = [], []
    paths = [str(p) for p in paths]
    for i in range(0, len(paths), chunk):
        for r in model.predict(paths[i : i + chunk], imgsz=imgsz, conf=conf, verbose=False):
            if r.boxes is not None and len(r.boxes):
                c = r.boxes.conf.cpu().numpy()
                k = int(np.argmax(c))
                out.append(float(c[k]))
                cls.append(int(r.boxes.cls.cpu().numpy()[k]))
            else:
                out.append(0.0)
                cls.append(-1)
    return (np.array(out), np.array(cls)) if with_class else np.array(out)


YOLO_MODELS = ("yolov8n", "yolo26n", "yolo26s", "yolo26m", "yolo26l")


def is_yolo(model: str) -> bool:
    """Ultralytics detectors (box output, no pixel map), including recipe variants such as
    yolov8n_r2 (configs/models/<name>.yaml)."""
    return model.startswith("yolo")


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
    data_yaml = export_yolo(
        train_manifest,
        store,
        scratch,
        degrade_fraction=cfg.get("degrade_fraction", 0.0),
        seed=cfg.get("seed", 42),
        classes=cfg.get("classes"),
        synthetic=cfg.get("synthetic"),
        repeat=cfg.get("repeat"),
        epoch_val_normals=cfg.get("epoch_val_normals"),
    )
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
            single_cls=not cfg.get("classes"),
            **(cfg.get("augment") or {}),  # Ultralytics augmentation overrides; defaults if absent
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
        # whole validation set for the reported metrics, also when training validated a subset
        full = scratch / "data_full.yaml"
        data_yaml = full if full.exists() else scratch / "data.yaml"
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
    s, top = image_scores(YOLO(str(best)), paths, imgsz, with_class=True)
    y = val["binary_label"].to_numpy()
    classes = cfg.get("classes")
    df = pd.DataFrame({"image_path": val["image_path"].to_numpy(), "label": y, "image_score": s})
    per_class = {}
    if classes:
        df["true_type"] = val["label_name"].to_numpy()
        df["top_type"] = [classes[k] if k >= 0 else "" for k in top]
        ap50 = dict(
            zip(val_metrics.box.ap_class_index.tolist(), val_metrics.box.ap50.tolist(), strict=True)
        )
        ap = dict(
            zip(val_metrics.box.ap_class_index.tolist(), val_metrics.box.ap.tolist(), strict=True)
        )
        for i, name in enumerate(classes):
            d = df[(df["label"] == 1) & (df["true_type"] == name)]
            per_class[name] = {
                "val_defect_frames": len(d),
                "box_map50": ap50.get(i),
                "box_map50_95": ap.get(i),
                # of this type's frames, share whose strongest box names this type
                "type_named_right": float((d["top_type"] == name).mean()) if len(d) else None,
                "frame_auroc_vs_normal": auroc(
                    np.r_[np.ones(len(d)), np.zeros(int((df["label"] == 0).sum()))],
                    np.r_[d["image_score"], df.loc[df["label"] == 0, "image_score"]],
                )
                if len(d)
                else None,
            }
    df.to_parquet(out / "val_scores.parquet", index=False)
    return {
        "per_class": per_class,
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
