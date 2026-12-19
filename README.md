# VisionInspect: fabric defect inspection

[![CI](https://github.com/bmaged23/industrial-visual-inspection-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/bmaged23/industrial-visual-inspection-platform/actions/workflows/ci.yml)
![Python 3.11-3.12](https://img.shields.io/badge/python-3.11%E2%80%933.12-blue)
![ONNX Runtime](https://img.shields.io/badge/serving-ONNX%20Runtime-005CED)
![Docker](https://img.shields.io/badge/docker-GHCR-2496ED)
![Data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey)

End-to-end visual inspection for continuous textile footage: six models trained and compared
on a real industrial dataset under one fair protocol, then the best two deployed as a GPU
service that screens every frame, outlines defects and raises alarms.

<!-- DEMO_GIF -->

## Results

Six model families were trained on [TSFabrics](https://doi.org/10.6084/m9.figshare.29573381)
(93,196 frames of moving fabric) with a group split by recording condition, so near-identical
frames never leak between train and test. Every threshold was chosen on validation only; the
test split was read once.

| Model | Family | Val AUROC | Val AP | Test AUROC [95% CI] | Test AP | Worst corruption (test AUROC) |
|---|---|---|---|---|---|---|
| **YOLOv8n** | Detector | **0.910** | 0.776 | **0.998** [0.996, 0.999] | 0.937 | **0.956** |
| **U-Net** | Segmentation | 0.811 | 0.572 | 0.990 [0.986, 0.996] | **0.951** | 0.740 |
| ResNet-18 | Classifier | 0.917 | **0.840** | 0.821 [0.406, 1.000] | 0.761 | 0.545 |
| PaDiM | Anomaly | 0.850 | 0.345 | 0.725 [0.282, 0.899] | 0.417 | 0.623 |
| PatchCore | Anomaly | 0.421 | 0.011 | 0.593 [0.252, 0.849] | 0.031 | 0.423 |
| EfficientAD | Anomaly | 0.337 | 0.009 | 0.439 [0.234, 0.757] | 0.024 | 0.350 |

Corruptions: brightness up/down, contrast, Gaussian noise, motion blur (moderate). Full numbers:
[model_comparison.csv](reports/metrics/model_comparison.csv).

**Deployed pipeline** (YOLOv8n + U-Net + event tracker, setting frozen on validation):

| Split | Defect events caught | False alarms | Notes |
|---|---|---|---|
| Validation | 18 of 26 | 3 (about 24 per hour) | setting chosen here |
| Test | TEST_EVENTS | TEST_FALSE | run once, unchanged |

| Hardware (ONNX Runtime) | YOLOv8n per frame | U-Net per flagged frame |
|---|---|---|
| GTX 1660 Ti laptop GPU | GPU_YOLO | GPU_UNET |
| 4-core CPU (Kaggle) | 102 ms | 603 ms |

**Honest limits.** All holes and most dropped stitches are caught, but rare defect types
(color deviation, oil stain, distortion: 10 to 28 frames each in the whole dataset) are missed.
That is a data limit, not a threshold choice. Dark lighting appears only in validation and test
under this split; a rebalanced split is being evaluated as a separate experiment. Details in the
[model card](docs/model_card.md).

## How it works

```mermaid
flowchart LR
    CAM[Camera frames<br/>800x640, 30 fps] --> API[FastAPI<br/>POST /inspect]
    API --> YOLO[YOLOv8n ONNX<br/>every frame]
    YOLO -- "box conf >= 0.60" --> UNET[U-Net ONNX<br/>flagged frames only]
    YOLO --> TRK[Event tracker<br/>3 hits in 10 frames]
    UNET --> OUT[Outlines + severity]
    TRK --> ALARM[Alarms]
    OUT --> RESP[JSON response]
    ALARM --> RESP
    ALARM --> DB[(Events SQLite)]
    API --> PROM[/metrics: Prometheus/] --> GRAF[Grafana]
```

Training and evaluation ran on Kaggle (T4 GPU for training, CPU sessions for evaluation),
driven by versioned kernels that embed the exact commit they run (`kaggle/`,
`scripts/kaggle_build.py`). ONNX matches PyTorch to < 1e-5.

## Run it

**Docker (models included):**

```bash
docker run --rm -p 8000:8000 ghcr.io/bmaged23/visioninspect:cpu
docker run --rm --gpus all -p 8000:8000 ghcr.io/bmaged23/visioninspect:gpu    # NVIDIA GPU
curl -F "file=@frame.png;type=image/png" -F stream_id=line1 localhost:8000/inspect
```

**From source:**

```bash
make setup && make test                       # needs uv
pip install onnxruntime-gpu fastapi uvicorn prometheus-client python-multipart
VI_DEPLOY=configs/deploy.yaml VI_YOLO_ONNX=yolov8n.onnx VI_UNET_ONNX=unet.onnx \
VI_PROVIDERS=CUDAExecutionProvider,CPUExecutionProvider \
  uvicorn visioninspect.serving.app:create_app --factory --port 8000
python scripts/bench_onnx.py --yolo yolov8n.onnx --unet unet.onnx     # speed on your machine
python scripts/soak_test.py --frames-dir frames/ --minutes 10          # sustained 30 fps load
```

Reproduce training and evaluation: see [notebooks/](notebooks/) and
[docs/architecture.md](docs/architecture.md). Project status: [STATUS.md](STATUS.md).

## Repository map

| Path | What |
|---|---|
| `src/visioninspect/data` | Dataset index (remote zip, no download), group split, label cleaning, loaders |
| `src/visioninspect/models` | ResNet-18, U-Net, YOLOv8n, PaDiM, PatchCore, EfficientAD |
| `src/visioninspect/evaluation`, `metrics` | Frame, pixel (AUPRO) and event metrics, bootstrap CIs, robustness |
| `src/visioninspect/pipeline.py` | Deployed pipeline: YOLO screening, U-Net outlines, tracker |
| `src/visioninspect/api` | FastAPI service, rate limiting, Prometheus metrics, drift monitor |
| `deploy/` | Dockerfiles, Compose stack (API, Prometheus, Grafana, MLflow, Airflow) |
| `kaggle/`, `scripts/` | Kaggle stages and every training / evaluation / deployment step |
| `reports/` | Data QA, metrics, thresholds, deployment results |

## Data

TSFabrics, Ni et al. (2026), CC BY 4.0,
[doi:10.6084/m9.figshare.29573381](https://doi.org/10.6084/m9.figshare.29573381). Known annotation
problems and the label-cleaning rule are in [reports/data_qa](reports/data_qa/README.md).
