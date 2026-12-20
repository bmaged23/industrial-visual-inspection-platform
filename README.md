<div align="center">

# VisionInspect

**Real-time fabric defect inspection: detect, outline and alarm on defects in continuous
textile footage.**

[![CI](https://github.com/bmaged23/industrial-visual-inspection-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/bmaged23/industrial-visual-inspection-platform/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB)
![PyTorch](https://img.shields.io/badge/training-PyTorch-EE4C2C)
![ONNX Runtime](https://img.shields.io/badge/serving-ONNX%20Runtime%20(CUDA)-005CED)
![Docker](https://img.shields.io/badge/image-ghcr.io-2496ED)
![Data](https://img.shields.io/badge/data-TSFabrics%20CC%20BY%204.0-lightgrey)

<!-- DEMO_GIF -->

</div>

Six model families were trained and compared on a real industrial dataset under one fair,
leakage-free protocol. The best two were then shipped as a GPU service. **YOLOv8n** screens
every frame, **U-Net** outlines the defect on flagged frames, and an **event tracker** turns
detections into alarms. Everything is reproducible from versioned code, with no thresholds
tuned on test data.

## Highlights

- **Fair model selection.** Supervised (ResNet-18, U-Net, YOLOv8n) and anomaly detection
  (PaDiM, PatchCore, EfficientAD) were trained with identical data, split and metrics. Results
  are reported with sequence-level bootstrap confidence intervals and under 5 image corruptions.
- **No leakage.** Recordings are split by condition (texture, speed, lighting), so
  near-identical frames never cross train/test. Every threshold was frozen on validation, and
  the test split was read once.
- **Alarm-level evaluation.** Beyond frame AUROC, the system is scored the way an operator
  sees it: defect events caught versus false alarms per hour.
- **Production path.** ONNX export with PyTorch parity < 1e-5, FastAPI service with Prometheus
  metrics, and a self-contained CPU/GPU Docker image with both models inside. CI covers lint,
  tests, smoke training and an image scan.
- **Honest reporting.** The limits (rare defect types, lighting coverage) are measured and
  written down, not hidden.

## Results

**Model comparison.** Frame-level, validation and sealed test. CIs come from resampling whole
test sequences.

| Model | Family | Val AUROC | Val AP | Test AUROC [95% CI] | Test AP | Worst corruption (test AUROC) |
|---|---|---|---|---|---|---|
| **YOLOv8n** | Detector | 0.910 | 0.776 | **0.998** [0.996, 0.999] | 0.937 | **0.956** |
| **U-Net** | Segmentation | 0.811 | 0.572 | 0.990 [0.986, 0.996] | **0.951** | 0.740 |
| ResNet-18 | Classifier | **0.917** | **0.840** | 0.821 [0.406, 1.000] | 0.761 | 0.545 |
| PaDiM | Anomaly | 0.850 | 0.345 | 0.725 [0.282, 0.899] | 0.417 | 0.623 |
| PatchCore | Anomaly | 0.421 | 0.011 | 0.593 [0.252, 0.849] | 0.031 | 0.423 |
| EfficientAD | Anomaly | 0.337 | 0.009 | 0.439 [0.234, 0.757] | 0.024 | 0.350 |

Why YOLOv8n + U-Net:
- YOLOv8n is the most robust screen: it keeps 0.956 AUROC under motion blur, where every other
  model drops to 0.74 or below. It also gives boxes for the tracker.
- U-Net adds pixel-accurate outlines (test AUPRO@5% 0.960) for severity.
- ResNet-18 ranks best on validation, but it generalizes poorly across sequences: its test CI
  spans 0.41 to 1.00.
- Full table: [`model_comparison.csv`](reports/metrics/model_comparison.csv).

**Deployed system** (thresholds and tracker frozen on validation):

| Split | Defect events caught | False alarms | Notes |
|---|---|---|---|
| Validation | 18 of 26 | 3 (about 24 per hour) | setting chosen here |
| Test | 12 of 20 | 5 (about 40 per hour) | run once, unchanged |

| Hardware (ONNX Runtime) | YOLOv8n per frame | U-Net per flagged frame |
|---|---|---|
| GTX 1660 Ti laptop GPU (CUDA) | 7.0 ms (p95 10.5 ms) | 25.3 ms |
| Same laptop, CPU | 46.9 ms | 254 ms |
| Kaggle 4-core CPU | 102 ms | 603 ms |

Served end to end on the laptop GPU (`POST /inspect`, PNG upload over HTTP), the API held
30 fps for 10 minutes: 18,001 requests, 0 errors, model time 15.6 ms on average.

**Limits.**
- Holes are caught reliably (10 of 10 on validation, 12 of 13 on test).
- Dropped stitches are the weak spot: 8 of 10 on validation but 0 of 7 on test, where the
  best YOLO score per event sits at 0.42 to 0.52, just under the frozen 0.60 threshold.
  Lowering it on test would be tuning on test, so the number stays as measured.
- Rare types (color deviation, oil stain, distortion) are missed: the dataset has only 10 to
  28 frames of each. That is a data limit, not a threshold choice.
- Dark lighting appears only in validation and test under this split.
- See the [model card](docs/model_card.md).

## Architecture

```mermaid
flowchart LR
    CAM["Camera<br/>800x640 @ 30 fps"] --> API["FastAPI<br/>POST /inspect"]
    API --> YOLO["YOLOv8n (ONNX)<br/>every frame"]
    YOLO -- "conf ≥ 0.60" --> UNET["U-Net (ONNX)<br/>flagged frames only"]
    YOLO --> TRK["Event tracker<br/>3 hits in 10 frames"]
    UNET --> SEV["Outlines + severity"]
    TRK --> ALARM["Alarm"]
    SEV --> RESP["JSON response"]
    ALARM --> RESP
    ALARM --> DB[("Event log")]
    API --> PROM["Prometheus /metrics"] --> GRAF["Grafana"]
```

U-Net runs only on the roughly 0.7% of frames YOLOv8n flags. That keeps the pixel-level model
off the critical path while every alarm still gets an outline. Package-level design:
[docs/architecture.md](docs/architecture.md).

## Quick start

**Run the service** (both models are inside the image):

```bash
docker run --rm -p 8000:8000 ghcr.io/bmaged23/visioninspect:cpu
docker run --rm --gpus all -p 8000:8000 ghcr.io/bmaged23/visioninspect:gpu   # NVIDIA GPU

curl -F "file=@frame.png;type=image/png" -F stream_id=line-1 localhost:8000/inspect
```

**Develop:**

```bash
make setup && make test            # uv; unit + integration tests on a synthetic dataset
make smoke                         # trains all six models for a few steps on CPU
```

**Reproduce**, step by step (each script documents its arguments, see
[scripts/](scripts/README.md)):

```bash
python scripts/data/build_index.py                     # index the 9.2 GB zip remotely
python scripts/data/make_split.py                      # group split + manifest
python scripts/training/train.py --model yolov8n --data TSfabrics.zip
python scripts/evaluation/evaluate_streams.py --model yolov8n --run runs/yolov8n/seed42 ...
python scripts/evaluation/sweep_alarm_thresholds.py ...  # alarm setting on validation
python scripts/deployment/build_deployment.py ...        # ONNX export, parity, val replay
python scripts/deployment/evaluate_on_test.py ...        # one sealed-test run + demo video
```

Training and full-dataset evaluation ran on Kaggle. [kaggle/](kaggle/README.md) builds kernels
that embed the exact commit they run.

## Repository structure

```
├── src/visioninspect/
│   ├── data/            dataset index (remote zip), label cleaning, group split, loaders
│   ├── models/          ResNet-18, U-Net, YOLOv8n, PaDiM, PatchCore, EfficientAD
│   ├── training/        training loop, validation-only threshold calibration
│   ├── inference/       PyTorch/ONNX backends, ONNX export, deployed pipeline
│   ├── postprocessing/  regions + severity, event tracker, overlays
│   ├── evaluation/      event matching, bootstrap CIs, robustness, deployment replay
│   ├── metrics/         AUROC/AP, AUPRO, overlap metrics
│   ├── serving/         FastAPI service, worker, operator dashboard
│   └── mlops/           model registry with release gates, drift monitor, provenance
├── scripts/             CLI entry points: data/ training/ evaluation/ deployment/
├── configs/             data source, frozen split, model recipes, thresholds, deploy setting
├── deploy/              Docker images, Compose stack, Prometheus, Grafana
├── kaggle/              kernel builder and stage runner (GPU training, CPU evaluation)
├── reports/             every number above, with the script that produced it
├── space/               Hugging Face Space demo (Gradio)
├── tests/               unit + end-to-end tests on a synthetic TSFabrics-shaped dataset
└── docs/                architecture, model card, original specification
```

## Engineering

| Area | What's in place |
|---|---|
| Testing | 76 tests: metrics, splits, tracker, ONNX parity, API, end-to-end replay on synthetic data |
| CI | Ruff lint/format, tests, smoke training of all six models, Docker build + smoke run, Trivy scan |
| Serving | ONNX Runtime (CUDA or CPU), rate limiting, upload limits, timeouts, health/readiness probes |
| Observability | Prometheus metrics (latency, flagged frames, alarms, drift PSI), Grafana dashboard, alert rules |
| MLOps | MLflow registry with release gates and rollback, Airflow retraining DAG, run provenance |
| Release | `publish` workflow: images to GHCR, models + model card + demo Space to Hugging Face |

## Data and license

[TSFabrics](https://doi.org/10.6084/m9.figshare.29573381), Ni et al. (2026), CC BY 4.0:
93,196 frames, 22 sequences, 7 defect types with pixel masks. Annotation issues found and the
cleaning rule applied are documented in [reports/data_qa](reports/data_qa/README.md).
Project status and decisions: [STATUS.md](STATUS.md).
