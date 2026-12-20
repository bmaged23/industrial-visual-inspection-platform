"""Unified inference behind the shared model contract, with PyTorch or ONNX Runtime backends.

``Predictor.predict(gray)`` takes an original 800 x 640 uint8 frame and returns a
``Prediction`` with the raw image score, optional continuous map and mask in original
coordinates, boxes and per-stage timings. Thresholds come from ``configs/thresholds.yaml``
(frozen on validation); with no threshold the label and mask stay ``None``.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from visioninspect.data.constants import IMAGENET_MEAN, IMAGENET_STD
from visioninspect.models.contract import Prediction
from visioninspect.postprocessing.localization import Letterbox
from visioninspect.postprocessing.regions import PostprocessConfig, localize

PIXEL_MODELS = {"unet", "padim", "patchcore", "efficient_ad"}


def preprocess(gray: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, Letterbox]:
    lb = Letterbox((gray.shape[1], gray.shape[0]), size)
    x = lb.apply(gray).astype(np.float32) / 255.0
    x = np.repeat(x[None], 3, 0)
    x = (x - np.array(IMAGENET_MEAN, np.float32)[:, None, None]) / np.array(
        IMAGENET_STD, np.float32
    )[:, None, None]
    return x[None].astype(np.float32), lb


@dataclass
class Thresholds:
    image: float | None = None
    pixel: float | None = None


class TorchBackend:
    name = "pytorch"

    def __init__(self, model_name: str, checkpoint: str | Path, device: str = "cpu"):
        import torch

        self.torch = torch
        self.device = torch.device(device)
        self.model_name = model_name
        if model_name in {"padim", "patchcore"}:
            from visioninspect.models.anomaly import load_anomaly

            self.model, ck = load_anomaly(checkpoint, self.device)
            self.input_size = tuple(ck.get("input_size", (256, 256)))
        else:
            from visioninspect.training.trainer import TrainConfig, build_model

            ck = torch.load(checkpoint, map_location=self.device, weights_only=False)
            cfg = TrainConfig.from_dict({**ck["config"], "pretrained": False})
            self.model = build_model(cfg).to(self.device).eval()
            self.model.load_state_dict(ck["model"])
            self.input_size = tuple(cfg.input_size)

    def __call__(self, x: np.ndarray):
        t = self.torch.from_numpy(x).to(self.device)
        with self.torch.no_grad():
            out = self.model(t)
            if self.device.type == "cuda":
                self.torch.cuda.synchronize()
        if self.model_name == "resnet18":
            return float(self.torch.sigmoid(out).flatten()[0]), None
        if self.model_name == "unet":
            prob = self.torch.sigmoid(out)[0, 0].cpu().numpy()
            return None, prob
        s, maps = out
        return float(s[0]), maps[0].cpu().numpy()


class OnnxBackend:
    name = "onnxruntime"

    def __init__(self, model_name: str, path: str | Path, input_size, providers=None):
        import onnxruntime as ort

        self.model_name = model_name
        self.sess = ort.InferenceSession(str(path), providers=providers or ["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        self.input_size = tuple(input_size)

    def __call__(self, x):
        outs = self.sess.run(None, {self.inp: x})
        if self.model_name == "resnet18":
            return float(1 / (1 + np.exp(-outs[0].ravel()[0]))), None
        if self.model_name == "unet":
            return None, 1 / (1 + np.exp(-outs[0][0, 0]))
        return float(outs[0].ravel()[0]), outs[1][0]


class YoloBackend:
    """Ultralytics YOLOv8 on the original frame (YOLO letterboxes internally).

    Returns (max box confidence, no map, boxes in original pixels with confidences)."""

    name = "pytorch"
    takes_raw = True

    def __init__(
        self, weights: str | Path, imgsz: int = 640, device: str = "cpu", model_name="yolov8n"
    ):
        from ultralytics import YOLO

        self.model_name = model_name
        self.model = YOLO(str(weights))
        if os.environ.get("OMP_NUM_THREADS"):  # ultralytics sets its own thread count
            import torch

            torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
        self.imgsz, self.device = int(imgsz), device
        self.input_size = (self.imgsz, self.imgsz)

    def __call__(self, gray: np.ndarray):
        bgr = np.repeat(gray[..., None], 3, 2)
        r = self.model.predict(
            bgr, imgsz=self.imgsz, conf=0.001, device=self.device, verbose=False
        )[0]
        if r.boxes is None or not len(r.boxes):
            return 0.0, None, []
        xyxy = r.boxes.xyxy.cpu().numpy()
        conf = r.boxes.conf.cpu().numpy()
        boxes = [(tuple(map(float, b)), float(c)) for b, c in zip(xyxy, conf, strict=True)]
        return float(conf.max()), None, boxes


class EfficientAdBackend:
    """Anomalib EfficientAD from its Lightning checkpoint, fed the same letterboxed frame the
    training adapter wrote to disk. Raw scores (no Anomalib post-processor). The map comes
    back in original coordinates."""

    name = "pytorch"
    takes_raw = True

    def __init__(self, checkpoint: str | Path, input_size=(256, 256), device: str = "cpu"):
        import torch
        from anomalib.models import EfficientAd

        self.torch = torch
        self.model_name = "efficient_ad"
        self.device = torch.device(device)
        self.model = EfficientAd.load_from_checkpoint(str(checkpoint), map_location=self.device)
        self.model.eval().to(self.device)
        self.input_size = tuple(input_size)

    def __call__(self, gray: np.ndarray):
        from visioninspect.postprocessing.localization import Letterbox

        lb = Letterbox((gray.shape[1], gray.shape[0]), self.input_size)
        x = lb.apply(gray).astype(np.float32) / 255.0
        t = self.torch.from_numpy(np.repeat(x[None], 3, 0)[None]).to(self.device)
        with self.torch.no_grad():
            out = self.model(t)
        amap = out.anomaly_map.squeeze().cpu().numpy().astype(np.float32)
        if amap.shape != x.shape:
            import cv2

            amap = cv2.resize(amap, x.shape[::-1], interpolation=cv2.INTER_LINEAR)
        return float(out.pred_score.flatten()[0]), lb.invert_map(amap)


def load_backend(model: str, run: str | Path, device: str = "cpu"):
    """Backend for a training run directory as written by scripts/training/train.py."""
    import json

    run = Path(run)
    if model.startswith("yolo"):
        summ = (
            json.loads((run / "summary.json").read_text())
            if (run / "summary.json").exists()
            else {}
        )
        imgsz = (summ.get("config") or {}).get("imgsz", 640)
        return YoloBackend(run / "train" / "weights" / "best.pt", imgsz, device, model)
    if model in ("efficient_ad", "efficientad"):
        summ = json.loads((run / "summary.json").read_text())
        size = (summ.get("config") or {}).get("input_size", (256, 256))
        cks = sorted((run / "anomalib").rglob("*.ckpt"), key=lambda p: p.stat().st_mtime)
        if not cks:
            raise FileNotFoundError(f"no Anomalib checkpoint under {run / 'anomalib'}")
        return EfficientAdBackend(cks[-1], size, device)
    ck = run / ("model.pt" if model in ("padim", "patchcore") else "best.pt")
    return TorchBackend(model, ck, device)


class Predictor:
    def __init__(
        self,
        backend,
        model_version: str,
        thresholds: Thresholds | None = None,
        post: dict | None = None,
    ):
        self.backend = backend
        self.model_version = model_version
        self.thr = thresholds or Thresholds()
        self.post = post or {}

    def predict(self, gray: np.ndarray, frame_id: str = "") -> Prediction:
        t0 = time.perf_counter()
        raw = getattr(self.backend, "takes_raw", False)
        if raw:  # backend letterboxes itself and returns original-coordinate outputs
            t1 = time.perf_counter()
            out = self.backend(gray)
        else:
            x, lb = preprocess(gray, self.backend.input_size)
            t1 = time.perf_counter()
            out = self.backend(x)
        score, pmap = out[0], out[1]
        native_boxes = out[2] if len(out) > 2 else None
        t2 = time.perf_counter()
        name = self.backend.model_name
        full = None
        loc = None
        if pmap is not None:
            # padding removed here (raw backends already did it)
            full = pmap.astype(np.float32) if raw else lb.invert_map(pmap.astype(np.float32))
            if score is None:  # U-Net: image score = max valid pixel probability
                score = float(full.max())
            if self.thr.pixel is not None:
                loc = localize(full, PostprocessConfig(self.thr.pixel, **self.post))
        t3 = time.perf_counter()
        label = None if self.thr.image is None else int(score >= self.thr.image)
        boxes = []
        if loc is not None:
            boxes = [
                {
                    "x1": r.box[0],
                    "y1": r.box[1],
                    "x2": r.box[0] + r.box[2],
                    "y2": r.box[1] + r.box[3],
                    "area_percent": r.area_percent,
                    "severity": r.severity,
                    "source": "mask",
                }
                for r in loc.regions
            ]
        elif native_boxes and self.thr.image is not None:  # detector: keep confident boxes
            h, w = gray.shape[:2]
            for (x1, y1, x2, y2), conf in native_boxes:
                if conf < self.thr.image:
                    continue
                pct = 100.0 * max(x2 - x1, 0) * max(y2 - y1, 0) / (w * h)
                crit, med = self.post.get("critical", 0.5), self.post.get("medium", 0.1)
                sev = "critical" if pct >= crit else "medium" if pct >= med else "low"
                boxes.append(
                    {
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                        "area_percent": pct,
                        "severity": f"{sev}_estimate",  # box area overstates true area
                        "confidence": conf,
                        "source": "box",
                    }
                )
        return Prediction(
            model_version=self.model_version,
            frame_id=frame_id,
            image_score=float(score),
            image_label=label,
            score_is_probability=name in {"resnet18", "unet"},
            pixel_map=full,
            binary_mask=None if loc is None else loc.mask,
            boxes=boxes,
            timing_ms={
                "preprocess": 1e3 * (t1 - t0),
                "model": 1e3 * (t2 - t1),
                "postprocess": 1e3 * (t3 - t2),
                "total": 1e3 * (t3 - t0),
            },
        )
