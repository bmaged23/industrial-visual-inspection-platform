# visioninspect: deployed inspection image

Real-time fabric defect inspection as one container. **YOLOv8n** screens every camera frame,
**U-Net** outlines the defect on flagged frames only, and an **event tracker** turns frame hits
into alarms (3 hits within 10 frames). Both ONNX models and the frozen setting
(`configs/deploy.yaml`) are baked in: no volumes, no downloads at start, no PyTorch.

## Quick start

```bash
# CPU (Docker Hub; the same tags are on ghcr.io/bmaged23/visioninspect)
docker run --rm -p 8000:8000 bmaged23/visioninspect:cpu
# NVIDIA GPU (driver 525+, NVIDIA Container Toolkit)
docker run --rm --gpus all -p 8000:8000 bmaged23/visioninspect:gpu

curl localhost:8000/ready                       # {"ready":true,"mode":"pipeline"}
curl -F "file=@frame.png;type=image/png" -F stream_id=line-1 -F frame_index=0 \
     localhost:8000/inspect
```

`POST /inspect` returns, per frame:

```json
{"stream_id": "line-1", "frame_index": 0, "model_version": "yolov8n+unet-seed42",
 "screen_score": 0.785, "flagged": true,
 "boxes": [{"box": [264, 441, 286, 541], "confidence": 0.785, "severity": "medium_estimate"}],
 "unet_score": 1.0,
 "regions": [{"box": [309, 337, 326, 451], "area_px": 1299, "area_percent": 0.25,
              "severity": "medium", "outline": [[320, 337], [314, 337], "..."]}],
 "alerts": [{"type": "event_confirmed", "event_id": "1ef8592364e5", "severity": "critical_estimate", "...": "..."}],
 "timing_ms": {"...": "..."}}
```

(Real response for `example_defect_1.png` from the model release, trimmed. Fast critical defects
confirm on the first frame; others need 3 hits in 10 frames.)

## Tags

| Tag | What it is |
|---|---|
| `cpu`, `gpu` | Latest build of `main` |
| `X.Y.Z-cpu`, `X.Y.Z-gpu` | Release `vX.Y.Z` (immutable) |
| `sha-<commit>-cpu`, `sha-<commit>-gpu` | Exact commit, for pinning and rollback |

Every tag passed CI first: lint, 77 tests, the model regression gate on a fixed validation
clip, then a smoke test of this image with the real models and a Trivy scan (no fixable
CRITICAL CVE). See [`.github/workflows/cd.yml`](https://github.com/bmaged23/industrial-visual-inspection-platform/blob/main/.github/workflows/cd.yml).

## What it does, measured

| | Value |
|---|---|
| Models | YOLOv8n (single "defect" class, 512x640) + U-Net with a ResNet-18 encoder, ONNX opset 17 |
| Validation replay | 18 of 26 defect events caught, 3 false alarms |
| Sealed test (run once) | 12 of 20 events, 5 false alarms (about 40 per hour) |
| GTX 1660 Ti, CUDA | YOLOv8n 7.0 ms per frame (about 130 fps), U-Net 25.3 ms on flagged frames |
| API soak, laptop GPU | 30 fps for 10 minutes: 18,001 requests, 0 errors |
| CPU (laptop) | YOLOv8n 46.9 ms, U-Net 254 ms |

Limits (rare defect types, dropped stitches on test) are in the
[model card](https://github.com/bmaged23/industrial-visual-inspection-platform/blob/main/docs/model_card.md).

## Endpoints

| Endpoint | Purpose |
|---|---|
| `POST /inspect` | One frame of a stream (`file`, `stream_id`, `frame_index`): boxes, outlines, alarms |
| `POST /streams/{id}/close` | End a stream, returns its events |
| `GET /events` | Recent alarms (SQLite at `/data/events.db`; mount `/data` to keep them) |
| `GET /health`, `/ready`, `/version` | Liveness, models loaded, model version and active execution providers |
| `GET /metrics` | Prometheus: latency, flagged frames, confirmed events, drift |

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `VI_PROVIDERS` | `CPUExecutionProvider` (`cpu`), `CUDAExecutionProvider,CPUExecutionProvider` (`gpu`) | ONNX Runtime providers, in order |
| `VI_THREADS` | all cores | ONNX Runtime intra-op threads |
| `VI_RATE_PER_MIN` | `6000` | Per-client rate limit |
| `VI_MAX_UPLOAD_MB` | service default | Largest accepted frame |
| `VI_TIMEOUT_S` | service default | Per-request inference timeout |
| `VI_DEPLOY`, `VI_YOLO_ONNX`, `VI_UNET_ONNX` | baked-in paths | Override the setting or the models |

The GPU image pins onnxruntime-gpu 1.22 (CUDA 12), so it runs on NVIDIA drivers 525 or newer.
onnxruntime-gpu 1.32 ships CUDA 13 libraries and silently falls back to CPU on older drivers;
`GET /version` lists the providers actually in use.

## Build it yourself

```bash
gh release download models-v1.0.0 -p '*.onnx' -D artifacts/deploy   # the two models
docker build -f deploy/Dockerfile.deploy -t visioninspect:cpu .
docker build -f deploy/Dockerfile.deploy -t visioninspect:gpu \
  --build-arg ORT="onnxruntime-gpu[cuda,cudnn]==1.22.0" \
  --build-arg PROVIDERS=CUDAExecutionProvider,CPUExecutionProvider .
deploy/smoke_test.sh visioninspect:cpu example_defect_1.png       # same check as CI
```

## Full stack (`compose.yaml`, `Dockerfile`)

API + dashboard + Prometheus + Grafana; profile `mlops` adds Postgres, MLflow and Airflow,
profile `gpu` the GPU API. `Dockerfile` is the research image (PyTorch backends, any model).

```bash
cp .env.example .env
docker compose -f deploy/compose.yaml up -d --build
docker compose -f deploy/compose.yaml --profile mlops up -d
```

Grafana dashboards and Prometheus alert rules are provisioned from `grafana/` and `prometheus/`.
