# VisionInspect: real-time fabric defect inspection

| [![CD](https://github.com/bmaged23/industrial-visual-inspection-platform/actions/workflows/cd.yml/badge.svg)](https://github.com/bmaged23/industrial-visual-inspection-platform/actions/workflows/cd.yml) | [![GitHub repository](https://img.shields.io/badge/source-GitHub-181717?logo=github)](https://github.com/bmaged23/industrial-visual-inspection-platform) | [![Hugging Face models](https://img.shields.io/badge/%F0%9F%A4%97%20models-bola23%2Fvisioninspect--fabric--defects-FFD21E)](https://huggingface.co/bola23/visioninspect-fabric-defects) | [![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU%20%7C%20CUDA%2012-005CED)](https://github.com/bmaged23/industrial-visual-inspection-platform/blob/main/deploy/Dockerfile.deploy) | [![MIT license](https://img.shields.io/badge/code-MIT-green)](https://github.com/bmaged23/industrial-visual-inspection-platform/blob/main/LICENSE) |
|:---:|:---:|:---:|:---:|:---:|

**Source code:** [github.com/bmaged23/industrial-visual-inspection-platform](https://github.com/bmaged23/industrial-visual-inspection-platform)

**Two images in this repository.** Pick one in the *Tag* menu above, or pull it directly:

| Image | Pull | Size |
|---|---|---|
| CPU | `docker pull bmaged23/visioninspect:cpu` | about 300 MB |
| NVIDIA GPU | `docker pull bmaged23/visioninspect:gpu` | about 2.2 GB |

One container that inspects textile footage frame by frame. **YOLOv8n** screens every frame,
**U-Net** outlines the defect on flagged frames, and an **event tracker** turns hits into alarms.
Both ONNX models and the frozen setting are baked in: no volumes, no downloads at start, no
PyTorch.

<p align="center">
  <img src="https://github.com/bmaged23/industrial-visual-inspection-platform/raw/main/docs/assets/demo_heldout_5min.gif" width="800" alt="Five minutes of held-out footage replayed through this image pipeline: YOLOv8n boxes, U-Net outlines, ground truth in magenta, red bar while an alarm is confirmed">
</p>

*This image's pipeline on 5 minutes of held-out footage at 10 fps in real time: the most defect-dense validation recording (24 defects in 20 s), then the sealed test split.*
*Left: camera frame. Right: YOLOv8n box (yellow), U-Net outline (colour), ground truth (magenta); red bar: confirmed alarm.*
*Full 7.8-minute video at 30 fps:*
*[demo_replay.mp4](https://github.com/bmaged23/industrial-visual-inspection-platform/raw/main/docs/assets/demo_replay.mp4).*

## Pick a tag

| Tag | Use it for | Size | Needs | YOLOv8n per frame |
|---|---|---|---|---|
| **`cpu`** | Any x86-64 machine, CI, edge boxes | about 300 MB | Docker | 47 ms (laptop CPU) |
| **`gpu`** | 30 fps lines with headroom | about 2.2 GB | NVIDIA driver 525+, NVIDIA Container Toolkit | 7 ms (GTX 1660 Ti) |

Both tags run the same models and the same setting, and give the same answers. The `gpu` image
falls back to CPU, with a warning, when no GPU is visible.

## Quick start

```bash
docker run --rm -p 8000:8000 bmaged23/visioninspect:cpu
# or, on an NVIDIA GPU
docker run --rm --gpus all -p 8000:8000 bmaged23/visioninspect:gpu

curl localhost:8000/ready        # {"ready":true,"mode":"pipeline"}
curl localhost:8000/version      # model version + execution providers actually in use

# inspect one frame (grayscale 800 x 640 PNG or JPEG)
curl -F "file=@frame.png;type=image/png" -F stream_id=line-1 -F frame_index=0 \
     localhost:8000/inspect
```

Interactive API docs: `http://localhost:8000/docs`. A test frame with a defect:
[example_defect_1.png](https://github.com/bmaged23/industrial-visual-inspection-platform/releases/download/models-v1.0.0/example_defect_1.png).

`POST /inspect` returns, per frame (real response for that example, trimmed):

```json
{"stream_id": "line-1", "frame_index": 0, "model_version": "yolov8n+unet-seed42",
 "screen_score": 0.785, "flagged": true,
 "boxes": [{"box": [264, 441, 286, 541], "confidence": 0.785, "severity": "medium_estimate"}],
 "unet_score": 1.0,
 "regions": [{"box": [309, 337, 326, 451], "area_px": 1299, "area_percent": 0.25,
              "severity": "medium", "outline": [[320, 337], [314, 337], "..."]}],
 "alerts": [{"type": "event_confirmed", "event_id": "1ef8592364e5", "...": "..."}],
 "timing_ms": {"...": "..."}}
```

Send a camera's frames in order with one `stream_id`: the tracker keeps state per stream and
alarms after 3 hits in 10 frames. Large (critical) defects alarm on the first frame.

## How it works

<p align="center">
  <img src="https://github.com/bmaged23/industrial-visual-inspection-platform/raw/main/docs/assets/architecture.svg" width="100%" alt="FastAPI POST /inspect; YOLOv8n screens every frame; U-Net outlines frames with confidence of at least 0.60; event tracker raises alarms; Prometheus /metrics">
</p>

| Stage | Model | Runs on | Output |
|---|---|---|---|
| Screen | YOLOv8n, one "defect" class, 512 × 640 | every frame | boxes + confidence; flag at ≥ 0.60 |
| Outline | U-Net, ResNet-34 encoder, 640 × 512 | flagged frames only (1 to 2%) | pixel outline, area, severity |
| Alarm | event tracker | every frame | alarm after 3 hits in 10 frames |

## Measured, not promised

| | Result |
|---|---|
| Sealed test split (run once, setting frozen on validation) | 12 of 20 defect events caught, 5 false alarms (about 40 per hour) |
| Validation | 18 of 26 events, 3 false alarms |
| Frame-level test AUROC | YOLOv8n 0.998, U-Net 0.990 |
| GTX 1660 Ti, CUDA | YOLOv8n 7.0 ms, U-Net 25.3 ms per flagged frame |
| Laptop CPU | YOLOv8n 47 ms, U-Net 254 ms |
| API soak, laptop GPU | 30 fps for 10 minutes: 18,001 requests, 0 errors |

Holes are caught reliably (12 of 13 on test); dropped stitches are the weak spot (0 of 7 on
test). Details and limits are in the
[model card](https://github.com/bmaged23/industrial-visual-inspection-platform/blob/main/docs/model_card.md)
and the [evaluation](https://github.com/bmaged23/industrial-visual-inspection-platform#evaluation).

## Endpoints

| Endpoint | Purpose |
|---|---|
| `POST /inspect` | One frame (`file`, `stream_id`, `frame_index`): boxes, outlines, alarms |
| `POST /streams/{id}/close` | End a stream; returns its events |
| `GET /events` | Recent alarms (`limit`, `severity`, `sequence_id`); SQLite at `/data/events.db` |
| `GET /health`, `GET /ready` | Liveness; models loaded |
| `GET /version` | Model version and active execution providers |
| `GET /metrics` | Prometheus: latency, flagged frames, confirmed events, drift |
| `GET /docs` | OpenAPI UI |

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `VI_PROVIDERS` | `CPUExecutionProvider` (`cpu`); `CUDAExecutionProvider,CPUExecutionProvider` (`gpu`) | ONNX Runtime providers, in order |
| `VI_THREADS` | all cores | ONNX Runtime intra-op threads |
| `VI_RATE_PER_MIN` | `6000` | Per-client rate limit |
| `VI_MAX_UPLOAD_MB` | service default | Largest accepted frame |
| `VI_TIMEOUT_S` | service default | Per-request inference timeout |
| `VI_DEPLOY`, `VI_YOLO_ONNX`, `VI_UNET_ONNX` | baked-in paths | Override the setting or the models |

Mount `/data` to keep the alarm log across restarts:
`docker run -v vi-data:/data -p 8000:8000 bmaged23/visioninspect:cpu`.

## Tags and trust

| Tag | What it is |
|---|---|
| `cpu`, `gpu` | Latest build of `main` |
| `X.Y.Z-cpu`, `X.Y.Z-gpu` | Release `vX.Y.Z` (immutable) |
| `sha-<commit>-cpu`, `sha-<commit>-gpu` | Exact commit, for pinning and rollback |

Every tag passed CI first: lint, the test suite, a model regression gate on a fixed validation
clip, then a smoke test of this image with the real models and a Trivy scan (no fixable
CRITICAL CVE). The same tags are on `ghcr.io/bmaged23/visioninspect`. Images carry OCI labels
(source, revision, licenses, model version):
`docker inspect bmaged23/visioninspect:cpu --format '{{json .Config.Labels}}'`.

The GPU image pins onnxruntime-gpu 1.22 (CUDA 12). Newer builds ship CUDA 13 and silently fall
back to CPU on older drivers; `GET /version` shows the providers really in use.

## Build it yourself

```bash
git clone https://github.com/bmaged23/industrial-visual-inspection-platform && cd industrial-visual-inspection-platform
gh release download models-v1.0.0 -p '*.onnx' -D artifacts/deploy
docker build -f deploy/Dockerfile.deploy -t visioninspect:cpu .
docker build -f deploy/Dockerfile.deploy -t visioninspect:gpu \
  --build-arg ORT="onnxruntime-gpu[cuda,cudnn]==1.22.0" \
  --build-arg PROVIDERS=CUDAExecutionProvider,CPUExecutionProvider .
deploy/smoke_test.sh visioninspect:cpu example_defect_1.png       # same check as CI
```

The full stack (API, operator dashboard, Prometheus, Grafana; profile `mlops` adds MLflow,
Postgres and Airflow) is `deploy/compose.yaml` in the repository.

## License

Code: MIT. Models: CC BY 4.0, trained on [TSFabrics](https://doi.org/10.6084/m9.figshare.29573381)
(Ni et al., 2026); please credit the dataset authors.
