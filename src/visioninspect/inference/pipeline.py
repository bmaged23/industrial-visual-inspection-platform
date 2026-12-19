"""Deployed inspection pipeline: YOLOv8n screens every frame, U-Net outlines flagged frames.

Alarm decisions come only from YOLOv8n boxes and the event tracker, exactly as the setting
was picked on validation (scripts/evaluation/sweep_alarm_thresholds.py, ``--tracker-grid``).
U-Net runs only on frames YOLOv8n flags and adds defect outlines and pixel areas to the output;
it never changes which frames are flagged or which events fire.

Both models run in ONNX Runtime, so the service needs neither PyTorch nor Ultralytics.
``YoloOnnx`` reproduces Ultralytics' predict path for this camera: rectangular letterbox
(800 x 640 frames -> 640 x 512 input, no padding), confidence >= 0.001, NMS at IoU 0.7, at
most 300 boxes, boxes scaled back to original pixels.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from visioninspect.postprocessing.event_tracker import Detection, EventTracker, TrackerConfig
from visioninspect.postprocessing.localization import severity


def rect_shape(frame_hw: tuple[int, int], imgsz: int = 640, stride: int = 32) -> tuple[int, int]:
    """Ultralytics' minimal rectangular letterbox (auto=True) for a frame size: (h, w)."""
    h0, w0 = frame_hw
    r = min(imgsz / h0, imgsz / w0)
    nh, nw = round(h0 * r), round(w0 * r)
    return nh + (imgsz - nh) % stride, nw + (imgsz - nw) % stride


def nms(boxes: np.ndarray, scores: np.ndarray, iou: float) -> np.ndarray:
    """Greedy NMS on xyxy boxes, highest score first; drops boxes with IoU > iou."""
    order = np.argsort(-scores, kind="stable")
    x1, y1, x2, y2 = boxes.T
    area = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        w = np.clip(np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]), 0, None)
        h = np.clip(np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]), 0, None)
        inter = w * h
        ov = inter / (area[i] + area[rest] - inter + 1e-9)
        order = rest[ov <= iou]
    return np.array(keep, int)


def ort_session(path: str | Path, threads: int | None = None, providers=None):
    import onnxruntime as ort

    so = ort.SessionOptions()
    if threads:
        so.intra_op_num_threads = int(threads)
        so.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), so, providers=providers or ["CPUExecutionProvider"])


class YoloOnnx:
    """YOLOv8 detector exported to ONNX with a static input of ``input_hw``.

    Call with an original grayscale frame; returns (max confidence, None, boxes) where boxes
    are ((x1, y1, x2, y2), confidence) in original pixels, like ``inference.YoloBackend``."""

    name = "onnxruntime"
    takes_raw = True

    def __init__(
        self,
        path: str | Path,
        input_hw: tuple[int, int] = (512, 640),
        conf_min: float = 0.001,
        iou: float = 0.7,
        max_det: int = 300,
        max_nms: int = 30000,
        threads: int | None = None,
        providers=None,
    ):
        self.model_name = "yolov8n"
        self.sess = ort_session(path, threads, providers)
        self.inp = self.sess.get_inputs()[0].name
        self.input_hw = tuple(int(v) for v in input_hw)
        self.input_size = self.input_hw[::-1]
        self.conf_min, self.iou, self.max_det, self.max_nms = conf_min, iou, max_det, max_nms

    def letterbox(self, gray: np.ndarray):
        h0, w0 = gray.shape[:2]
        H, W = self.input_hw
        r = min(H / h0, W / w0)
        nh, nw = round(h0 * r), round(w0 * r)
        img = (
            gray
            if (nh, nw) == (h0, w0)
            else cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_LINEAR)
        )
        top, left = int(round((H - nh) / 2 - 0.1)), int(round((W - nw) / 2 - 0.1))
        out = np.full((H, W), 114, np.uint8)
        out[top : top + nh, left : left + nw] = img
        return out, r, left, top

    def __call__(self, gray: np.ndarray):
        img, r, left, top = self.letterbox(gray)
        x = np.repeat((img.astype(np.float32) / 255.0)[None, None], 3, 1)
        pred = self.sess.run(None, {self.inp: x})[0][0].T  # (N, 4 + classes)
        conf, cls = pred[:, 4:].max(1), pred[:, 4:].argmax(1)
        keep = conf > self.conf_min
        pred, conf, cls = pred[keep], conf[keep], cls[keep]
        if not len(conf):
            return 0.0, None, []
        if len(conf) > self.max_nms:
            top_k = np.argsort(-conf, kind="stable")[: self.max_nms]
            pred, conf, cls = pred[top_k], conf[top_k], cls[top_k]
        cx, cy, w, h = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
        xyxy = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
        k = nms(xyxy + (cls * 7680.0)[:, None], conf, self.iou)[: self.max_det]  # per class
        xyxy, conf = xyxy[k], conf[k]
        h0, w0 = gray.shape[:2]
        xyxy = (xyxy - np.array([left, top, left, top], np.float32)) / r
        xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, w0)
        xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, h0)
        boxes = [(tuple(map(float, b)), float(c)) for b, c in zip(xyxy, conf, strict=True)]
        return float(conf.max()), None, boxes


@dataclass
class DeployConfig:
    yolo_threshold: float = 0.60
    unet_pixel_threshold: float = 0.95
    unet_min_region_px: int = 1024
    run_unet: bool = True
    tracker: TrackerConfig = field(
        default_factory=lambda: TrackerConfig(
            confirm_hits=3, confirm_window=10, max_gap=10, centroid_max_px=200.0
        )
    )
    yolo_input_hw: tuple[int, int] = (512, 640)
    unet_input_size: tuple[int, int] = (640, 512)  # width, height
    model_version: str = "yolov8n+unet"

    @classmethod
    def from_yaml(cls, path: str | Path) -> DeployConfig:
        import yaml

        d = yaml.safe_load(Path(path).read_text()) or {}
        t = d.pop("tracker", {}) or {}
        for k in ("yolo_input_hw", "unet_input_size"):
            if k in d:
                d[k] = tuple(d[k])
        return cls(**d, tracker=TrackerConfig(**t))


class InspectionPipeline:
    """Stateful per stream: frames of one stream must arrive in order."""

    def __init__(self, screen, unet=None, cfg: DeployConfig | None = None):
        self.screen = screen
        self.cfg = cfg or DeployConfig()
        self.unet = None
        if unet is not None and self.cfg.run_unet:
            from visioninspect.inference.backends import Predictor, Thresholds

            self.unet = Predictor(unet, "unet", Thresholds(None, self.cfg.unet_pixel_threshold))
        self.trackers: dict[str, EventTracker] = {}
        self.next_index: dict[str, int] = {}

    @property
    def backend_name(self) -> str:
        return getattr(self.screen, "name", "unknown")

    @property
    def providers(self) -> list[str]:
        """Execution providers ONNX Runtime really uses for the screening model."""
        sess = getattr(self.screen, "sess", None)
        return list(sess.get_providers()) if sess is not None else []

    def tracker(self, stream_id: str) -> EventTracker:
        if stream_id not in self.trackers:
            self.trackers[stream_id] = EventTracker(
                stream_id, self.cfg.model_version, self.backend_name, self.cfg.tracker
            )
        return self.trackers[stream_id]

    def detections(self, gray: np.ndarray, frame_index: int, boxes) -> list[Detection]:
        """YOLO boxes at or above the threshold, as the validation sweep built them."""
        h, w = gray.shape[:2]
        out = []
        for (x1, y1, x2, y2), c in boxes:
            if c >= self.cfg.yolo_threshold:
                pct = 100.0 * max(x2 - x1, 0) * max(y2 - y1, 0) / (w * h)
                out.append(
                    Detection(frame_index, (x1, y1, x2, y2), c, severity(pct) + "_estimate", pct)
                )
        return out

    def outlines(self, gray: np.ndarray) -> tuple[list[dict], float | None, float]:
        t0 = time.perf_counter()
        p = self.unet.predict(gray)
        regions = []
        if p.binary_mask is not None:
            n, lab, stats, _ = cv2.connectedComponentsWithStats(p.binary_mask.astype(np.uint8), 8)
            for i in range(1, n):
                x, y, bw, bh, area = (int(v) for v in stats[i])
                if area < self.cfg.unet_min_region_px:
                    continue
                cs, _ = cv2.findContours(
                    (lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                c = max(cs, key=cv2.contourArea)
                c = cv2.approxPolyDP(c, 1.5, True)[:, 0, :]
                pct = 100.0 * area / (gray.shape[0] * gray.shape[1])
                regions.append(
                    {
                        "box": [x, y, x + bw, y + bh],
                        "area_px": area,
                        "area_percent": pct,
                        "severity": severity(pct),
                        "outline": c.astype(int).tolist(),
                    }
                )
        return regions, float(p.image_score), 1e3 * (time.perf_counter() - t0)

    def process(
        self, gray: np.ndarray, stream_id: str = "default", frame_index: int | None = None
    ) -> dict:
        if frame_index is None:
            frame_index = self.next_index.get(stream_id, 0)
        self.next_index[stream_id] = frame_index + 1
        t0 = time.perf_counter()
        score, _, boxes = self.screen(gray)
        t1 = time.perf_counter()
        flagged = score >= self.cfg.yolo_threshold
        dets = self.detections(gray, frame_index, boxes) if flagged else []
        regions, unet_score, unet_ms = [], None, 0.0
        if flagged and self.unet is not None:
            regions, unet_score, unet_ms = self.outlines(gray)
        t2 = time.perf_counter()
        alerts = self.tracker(stream_id).update(frame_index, dets, 1e3 * (t2 - t0))
        t3 = time.perf_counter()
        return {
            "stream_id": stream_id,
            "frame_index": frame_index,
            "model_version": self.cfg.model_version,
            "screen_score": float(score),
            "flagged": bool(flagged),
            "boxes": [
                {"box": list(d.box), "confidence": d.score, "severity": d.severity} for d in dets
            ],
            "unet_score": unet_score,
            "regions": regions,
            "alerts": alerts,
            "timing_ms": {
                "screen": 1e3 * (t1 - t0),
                "unet": unet_ms,
                "tracker": 1e3 * (t3 - t2),
                "total": 1e3 * (t3 - t0),
            },
        }

    def close(self, stream_id: str) -> list:
        """End a stream; returns its events (confirmed and provisional)."""
        tr = self.trackers.pop(stream_id, None)
        self.next_index.pop(stream_id, None)
        return tr.close() if tr else []


def load_pipeline(
    yolo_onnx: str | Path,
    unet_onnx: str | Path | None,
    cfg: DeployConfig | None = None,
    threads: int | None = None,
    providers: list[str] | None = None,
) -> InspectionPipeline:
    """``providers``: ONNX Runtime execution providers in order of preference, e.g.
    ["CUDAExecutionProvider", "CPUExecutionProvider"] on a GPU machine. Default CPU."""
    from visioninspect.inference.backends import OnnxBackend

    cfg = cfg or DeployConfig()
    screen = YoloOnnx(yolo_onnx, cfg.yolo_input_hw, threads=threads, providers=providers)
    unet = None
    if unet_onnx and cfg.run_unet:
        unet = OnnxBackend("unet", unet_onnx, cfg.unet_input_size, providers)
        if threads:
            unet.sess = ort_session(unet_onnx, threads, providers)
            unet.inp = unet.sess.get_inputs()[0].name
    return InspectionPipeline(screen, unet, cfg)
