# deploy

## Self-contained inspection image (`Dockerfile.deploy`)

Both ONNX models (YOLOv8n, U-Net) and `configs/deploy.yaml` are baked in; it serves
`POST /inspect` on port 8000 with no volumes or environment needed. Serving dependencies only
(ONNX Runtime, FastAPI, OpenCV): no PyTorch.

```bash
# models from the GitHub Release (or the vi-deploy Kaggle output) into artifacts/deploy/
docker build -f deploy/Dockerfile.deploy -t visioninspect:cpu .
docker build -f deploy/Dockerfile.deploy -t visioninspect:gpu \
  --build-arg ORT="onnxruntime-gpu[cuda,cudnn]==1.22.0" \
  --build-arg PROVIDERS=CUDAExecutionProvider,CPUExecutionProvider .
docker run --rm -p 8000:8000 visioninspect:cpu
docker run --rm --gpus all -p 8000:8000 visioninspect:gpu        # needs the NVIDIA container toolkit
```

The GPU image pins onnxruntime-gpu 1.22 (CUDA 12), so it runs on NVIDIA drivers 525 or newer.
onnxruntime-gpu 1.32 ships CUDA 13 libraries and silently falls back to CPU on older drivers;
check `GET /version`, which lists the active execution providers.

Published images: `ghcr.io/bmaged23/visioninspect:cpu` and `:gpu`, built and smoke-tested by
`.github/workflows/cd.yml` on every push to main and every version tag.

| Endpoint | Purpose |
|---|---|
| `POST /inspect` | One frame of a stream (`file`, `stream_id`, `frame_index`): boxes, outlines, alarms |
| `POST /streams/{id}/close` | End a stream, returns its events |
| `GET /events` | Recent alarms (SQLite) |
| `GET /health`, `/ready`, `/version` | Liveness, model loaded, model version and execution providers |
| `GET /metrics` | Prometheus metrics: latency, flagged frames, confirmed events, drift |

## Full stack (`compose.yaml`, `Dockerfile`)

API + dashboard + Prometheus + Grafana; profile `mlops` adds Postgres, MLflow and Airflow,
profile `gpu` the GPU API. `Dockerfile` is the research image (PyTorch backends, any model).

```bash
cp .env.example .env
docker compose -f deploy/compose.yaml up -d --build
docker compose -f deploy/compose.yaml --profile mlops up -d
```

Grafana dashboards and Prometheus alert rules are provisioned from `grafana/` and `prometheus/`.
