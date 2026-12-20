"""Inspection API: /health, /ready, /version, POST /predict, /events, /metrics.

Configuration by environment variables (see .env.example):
  VI_DEPLOY          configs/deploy.yaml: serve the YOLOv8n + U-Net pipeline at POST /inspect
  VI_YOLO_ONNX       YOLOv8n ONNX file for the pipeline
  VI_UNET_ONNX       U-Net ONNX file for the pipeline (optional: no outlines without it)
  VI_THREADS         ONNX Runtime threads for the pipeline
  VI_MODEL           model name (resnet18 | unet | padim | patchcore)
  VI_CHECKPOINT      path to the checkpoint; unset -> service runs but is not ready
  VI_MODEL_VERSION   version string reported in every prediction
  VI_THRESHOLDS      thresholds.yaml (frozen on validation)
  VI_EVENTS_DB       SQLite file for alert history
  VI_MAX_UPLOAD_MB, VI_RATE_PER_MIN, VI_TIMEOUT_S
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

from visioninspect import __version__
from visioninspect.postprocessing.event_tracker import AlertSink

ALLOWED = {"image/jpeg", "image/png", "image/bmp", "application/octet-stream"}


class RateLimiter:
    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self.hits: dict[str, deque] = defaultdict(deque)
        self.lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self.lock:
            q = self.hits[key]
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= self.per_minute:
                return False
            q.append(now)
            return True


def _load_predictor():
    ck = os.environ.get("VI_CHECKPOINT")
    if not ck:
        return None, "VI_CHECKPOINT not set"
    try:
        import yaml

        from visioninspect.inference.backends import Predictor, Thresholds, TorchBackend

        name = os.environ.get("VI_MODEL", "unet")
        backend = TorchBackend(name, ck, "cuda" if os.environ.get("VI_DEVICE") == "cuda" else "cpu")
        thr = Thresholds()
        tpath = os.environ.get("VI_THRESHOLDS")
        if tpath and os.path.exists(tpath):
            t = (yaml.safe_load(open(tpath)) or {}).get("models", {}).get(name, {})
            thr = Thresholds(t.get("image"), t.get("pixel"))
        return Predictor(backend, os.environ.get("VI_MODEL_VERSION", f"{name}-local"), thr), None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


log = logging.getLogger("visioninspect.serving")
GPU_PROVIDERS = ("CUDAExecutionProvider", "TensorrtExecutionProvider")


def cuda_device_count() -> int:
    """Number of CUDA devices the NVIDIA driver reports; 0 without a driver or a GPU.

    Asked from the driver directly (libcuda), because creating an ONNX Runtime CUDA session on
    a machine without a GPU can crash the process instead of raising."""
    import ctypes

    try:
        cuda = ctypes.CDLL("libcuda.so.1")
        n = ctypes.c_int(0)
        if cuda.cuInit(0) != 0 or cuda.cuDeviceGetCount(ctypes.byref(n)) != 0:
            return 0
        return n.value
    except OSError:
        return 0


def usable_providers(providers: list[str]) -> list[str]:
    """Drop GPU execution providers when no CUDA device is visible, so the GPU image falls back
    to CPU (with a warning) on a machine or container without a GPU."""
    if any(p in GPU_PROVIDERS for p in providers) and cuda_device_count() == 0:
        cpu = [p for p in providers if p not in GPU_PROVIDERS] or ["CPUExecutionProvider"]
        log.warning("no CUDA device visible: using %s instead of %s", cpu, providers)
        return cpu
    return providers


def _load_pipeline():
    cfg_path, yolo = os.environ.get("VI_DEPLOY"), os.environ.get("VI_YOLO_ONNX")
    if not (cfg_path and yolo):
        return None, None
    try:
        from visioninspect.inference.pipeline import DeployConfig, load_pipeline

        threads = int(os.environ["VI_THREADS"]) if os.environ.get("VI_THREADS") else None
        cfg = DeployConfig.from_yaml(cfg_path)
        prov = os.environ.get("VI_PROVIDERS")  # e.g. CUDAExecutionProvider,CPUExecutionProvider
        providers = [p.strip() for p in prov.split(",") if p.strip()] if prov else None
        if providers:
            providers = usable_providers(providers)
        if providers and any(p in GPU_PROVIDERS for p in providers):
            try:
                import onnxruntime as ort

                ort.preload_dlls()  # CUDA/cuDNN from pip nvidia-* wheels, if present
            except Exception:
                pass
        pl = load_pipeline(yolo, os.environ.get("VI_UNET_ONNX"), cfg, threads, providers)
        return pl, None
    except Exception as e:
        return None, f"pipeline: {type(e).__name__}: {e}"


def create_app(predictor=None, load_from_env: bool = True, pipeline=None) -> FastAPI:
    app = FastAPI(title="VisionInspect", version=__version__)
    reg = CollectorRegistry()
    m_req = Counter("vi_requests_total", "Requests", ["endpoint", "status"], registry=reg)
    m_lat = Histogram(
        "vi_predict_latency_seconds",
        "Predict latency",
        registry=reg,
        buckets=(0.005, 0.01, 0.02, 0.033, 0.05, 0.1, 0.2, 0.5, 1, 2),
    )
    m_ready = Gauge("vi_ready", "1 when a model is loaded", registry=reg)
    m_alerts = Counter("vi_defect_frames_total", "Frames labelled defect by /predict", registry=reg)
    m_info = Gauge("vi_model_info", "Model version", ["version"], registry=reg)
    m_psi = Gauge("vi_drift_psi", "Max PSI of the last full drift window", registry=reg)
    drift = None
    ref_path = os.environ.get("VI_DRIFT_REFERENCE")  # JSON {feature: [values]} from validation
    if ref_path and os.path.exists(ref_path):
        import json

        from visioninspect.mlops.drift import DriftMonitor

        drift = DriftMonitor(json.loads(open(ref_path).read()))

    error = None
    if pipeline is None and load_from_env:
        pipeline, error = _load_pipeline()
    if predictor is None and pipeline is None and load_from_env and error is None:
        predictor, error = _load_predictor()
    state = {"predictor": predictor, "pipeline": pipeline, "error": error}
    m_ready.set(1 if (predictor or pipeline) else 0)
    if predictor:
        m_info.labels(predictor.model_version).set(1)
    if pipeline:
        m_info.labels(pipeline.cfg.model_version).set(1)
    m_events = Counter("vi_events_confirmed_total", "Confirmed defect events", registry=reg)
    m_flag = Counter("vi_frames_flagged_total", "Frames flagged by the screen", registry=reg)
    pipe_pool = ThreadPoolExecutor(max_workers=1)  # one worker keeps each stream in order
    limiter = RateLimiter(int(os.environ.get("VI_RATE_PER_MIN", "600")))
    max_bytes = int(float(os.environ.get("VI_MAX_UPLOAD_MB", "8")) * 2**20)
    timeout = float(os.environ.get("VI_TIMEOUT_S", "5"))
    pool = ThreadPoolExecutor(max_workers=2)
    sink = AlertSink(sqlite=os.environ.get("VI_EVENTS_DB", ":memory:"))
    app.state.sink = sink

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/ready")
    def ready():
        if state["predictor"] is None and state["pipeline"] is None:
            return JSONResponse({"ready": False, "reason": state["error"]}, status_code=503)
        return {"ready": True, "mode": "pipeline" if state["pipeline"] else "model"}

    @app.get("/version")
    def version():
        p, pl = state["predictor"], state["pipeline"]
        if pl is not None:
            return {
                "service": __version__,
                "model_version": pl.cfg.model_version,
                "backend": pl.backend_name,
                "providers": pl.providers,
                "yolo_threshold": pl.cfg.yolo_threshold,
                "tracker": pl.cfg.tracker.__dict__,
            }
        return {
            "service": __version__,
            "model_version": p.model_version if p else None,
            "backend": p.backend.name if p else None,
        }

    async def _read_image(file: UploadFile, endpoint: str):
        if file.content_type not in ALLOWED:
            m_req.labels(endpoint, "415").inc()
            raise HTTPException(415, f"unsupported content type {file.content_type}")
        data = await file.read(max_bytes + 1)
        if len(data) > max_bytes:
            m_req.labels(endpoint, "413").inc()
            raise HTTPException(413, "file too large")
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
        if img is None or img.ndim != 2 or min(img.shape) < 16 or max(img.shape) > 4096:
            m_req.labels(endpoint, "400").inc()
            raise HTTPException(400, "not a decodable image of acceptable size")
        return img

    @app.post("/inspect")
    async def inspect(
        request: Request,
        file: UploadFile = File(...),  # noqa: B008
        stream_id: str = Form("default"),
        frame_index: int | None = Form(None),
    ):
        """One frame of a stream through YOLOv8n screening, U-Net outlines and the event
        tracker. Send each stream's frames in order; alerts fire when an event confirms."""
        client = request.client.host if request.client else "unknown"
        if not limiter.allow(client):
            m_req.labels("inspect", "429").inc()
            raise HTTPException(429, "rate limit exceeded")
        pl = state["pipeline"]
        if pl is None:
            m_req.labels("inspect", "503").inc()
            raise HTTPException(503, "pipeline not loaded")
        if len(stream_id) > 128:
            raise HTTPException(422, "stream_id too long")
        img = await _read_image(file, "inspect")
        loop = asyncio.get_running_loop()
        t0 = time.perf_counter()
        try:
            out = await asyncio.wait_for(
                loop.run_in_executor(pipe_pool, pl.process, img, stream_id, frame_index),
                timeout,
            )
        except TimeoutError:
            m_req.labels("inspect", "504").inc()
            raise HTTPException(504, "inference timed out") from None
        m_lat.observe(time.perf_counter() - t0)
        m_req.labels("inspect", "200").inc()
        if out["flagged"]:
            m_flag.inc()
        for a in out["alerts"]:
            if a.get("type") == "event_confirmed":
                m_events.inc()
            sink.write({k: v for k, v in a.items() if k not in ("frames", "frame_boxes")})
        return out

    @app.post("/streams/{stream_id}/close")
    def close_stream(stream_id: str):
        pl = state["pipeline"]
        if pl is None:
            raise HTTPException(503, "pipeline not loaded")
        evs = pl.close(stream_id)
        return {
            "stream_id": stream_id,
            "events": [
                {k: v for k, v in e.to_dict().items() if k not in ("frames", "frame_boxes")}
                for e in evs
            ],
        }

    @app.post("/predict")
    async def predict(request: Request, file: UploadFile = File(...)):  # noqa: B008
        client = request.client.host if request.client else "unknown"
        if not limiter.allow(client):
            m_req.labels("predict", "429").inc()
            raise HTTPException(429, "rate limit exceeded")
        if state["predictor"] is None:
            m_req.labels("predict", "503").inc()
            raise HTTPException(503, "model not loaded")
        if file.content_type not in ALLOWED:
            m_req.labels("predict", "415").inc()
            raise HTTPException(415, f"unsupported content type {file.content_type}")
        data = await file.read(max_bytes + 1)
        if len(data) > max_bytes:
            m_req.labels("predict", "413").inc()
            raise HTTPException(413, "file too large")
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
        if img is None or img.ndim != 2 or min(img.shape) < 16 or max(img.shape) > 4096:
            m_req.labels("predict", "400").inc()
            raise HTTPException(400, "not a decodable image of acceptable size")
        loop = asyncio.get_running_loop()
        t0 = time.perf_counter()
        try:
            pred = await asyncio.wait_for(
                loop.run_in_executor(pool, state["predictor"].predict, img, file.filename or ""),
                timeout,
            )
        except TimeoutError:
            m_req.labels("predict", "504").inc()
            raise HTTPException(504, "inference timed out") from None
        m_lat.observe(time.perf_counter() - t0)
        if drift is not None:
            from visioninspect.mlops.drift import frame_stats

            rec = drift.update({**frame_stats(img), "anomaly_score": pred.image_score})
            if rec:
                m_psi.set(max(rec["psi"].values()))
        m_req.labels("predict", "200").inc()
        if pred.image_label == 1:
            m_alerts.inc()
            sink.write(
                {
                    "type": "frame_defect",
                    "frame_id": pred.frame_id,
                    "score": pred.image_score,
                    "model_version": pred.model_version,
                    "severity": max((b["severity"] for b in pred.boxes), default=None),
                }
            )
        return pred.to_json()

    @app.get("/events")
    def events(limit: int = 100, severity: str | None = None, sequence_id: str | None = None):
        if not 1 <= limit <= 1000:
            raise HTTPException(422, "limit must be 1..1000")
        return sink.history(limit, severity, sequence_id)

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(reg), media_type=CONTENT_TYPE_LATEST)

    return app
