<div align="center">

# VisionInspect

**Real-time fabric defect inspection: detect, outline and alarm on defects in continuous
textile footage.**

[![CI](https://github.com/bmaged23/industrial-visual-inspection-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/bmaged23/industrial-visual-inspection-platform/actions/workflows/ci.yml)
[![CD](https://github.com/bmaged23/industrial-visual-inspection-platform/actions/workflows/cd.yml/badge.svg)](https://github.com/bmaged23/industrial-visual-inspection-platform/actions/workflows/cd.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB)
![PyTorch](https://img.shields.io/badge/training-PyTorch-EE4C2C)
![ONNX Runtime](https://img.shields.io/badge/serving-ONNX%20Runtime%20(CUDA)-005CED)
[![Docker Hub](https://img.shields.io/badge/Docker%20Hub-bmaged23%2Fvisioninspect-2496ED?logo=docker&logoColor=white)](https://hub.docker.com/r/bmaged23/visioninspect)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20model-bola23%2Fvisioninspect--fabric--defects-FFD21E)](https://huggingface.co/bola23/visioninspect-fabric-defects)
[![GHCR](https://img.shields.io/badge/GHCR-visioninspect-2496ED?logo=github)](https://github.com/bmaged23/industrial-visual-inspection-platform/pkgs/container/visioninspect)
![License](https://img.shields.io/badge/code-MIT-green)
![Data](https://img.shields.io/badge/models%20%26%20data-CC%20BY%204.0-lightgrey)

<p align="center">
  <img src="docs/assets/demo_heldout_5min.gif" width="800" alt="Five minutes of held-out footage (a defect-dense validation recording, then the sealed test split) replayed through the deployed pipeline: YOLOv8n boxes, U-Net outlines, ground truth in magenta, red bar while an alarm is confirmed, timeline of defects and alarms">
  <br><sub><b>Five minutes of held-out footage, in camera order, nothing repeated, at 10 fps in real time.</b>
  It opens on the most defect-dense recording the models never trained on (validation
  T1_S174_I108_1: 24 defects in 20 s, 18 caught; validation was used to pick the threshold),
  then plays the sealed test split from its first recording. Left: camera frame. Right:
  YOLOv8n box (yellow), U-Net outline (severity colour), ground truth (magenta); the bar turns
  red while the tracker confirms an alarm, and the timeline marks ground-truth defects and
  alarms. Headline numbers below come from the full test run, not from this clip. All
  7.8 minutes at 30 fps: <a href="docs/assets/demo_replay.mp4">demo_replay.mp4</a>.</sub>
</p>

</div>

Six model families were trained and compared on a real industrial dataset under one fair,
leakage-free protocol. The best two were then shipped as a GPU service. **YOLOv8n** screens
every frame, **U-Net** outlines the defect on flagged frames, and an **event tracker** turns
detections into alarms. Everything is reproducible from versioned code, with no thresholds
tuned on test data.

<p align="center"><img src="docs/assets/at_a_glance.svg" width="100%" alt="At a glance: test frame AUROC 0.998; 12 of 20 defect events caught on the sealed test; 7 ms per frame on GPU; 0 errors in a 10-minute 30 fps soak; 300 MB CPU image with both models"></p>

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
  metrics, and a self-contained CPU/GPU Docker image with both models inside. CI/CD builds,
  smoke-tests, scans and ships that image to Docker Hub and GHCR on every merge and tag.
- **Honest reporting.** The limits (rare defect types, lighting coverage) are measured and
  written down, not hidden.

## Contents

[Architecture](#architecture) · [Evaluation](#evaluation) · [Design decisions](#design-decisions) · [Docker](#docker) · [API](#api) ·
[Performance](#performance) · [CI/CD](#cicd) · [Develop and reproduce](#develop-and-reproduce) ·
[Repository structure](#repository-structure)

## Architecture

<p align="center"><img src="docs/assets/architecture.svg" width="100%" alt="Camera frames go to FastAPI POST /inspect; YOLOv8n screens every frame; frames with confidence of at least 0.60 go to U-Net for outlines and severity; YOLOv8n boxes feed the event tracker, which raises an alarm after 3 hits in 10 frames; outlines and alarms return in the JSON response; Prometheus scrapes /metrics"></p>

U-Net runs only on the frames YOLOv8n flags (0.7% on validation, 2.0% on test). That keeps the
pixel-level model off the critical path while every alarm still gets an outline. Fast critical
defects (a box over 0.5% of the frame) alarm on the first frame. Package-level design:
[docs/architecture.md](docs/architecture.md).

## Evaluation

<p align="center"><img src="docs/assets/protocol.svg" width="100%" alt="Evaluation protocol: 93,196 frames grouped by recording condition into train (6 groups, 66,385 frames), validation (8 groups, 13,412 frames) and sealed test (5 groups, 13,399 frames); train fits all six models, validation picks the model, thresholds and tracker, test is run once"></p>

**Protocol.**
- **Split by recording condition.** All takes of one texture, speed and lighting setting stay
  in one split (train 6 groups, validation 8, test 5; seed 42), so near-identical frames never
  cross train and test.
- **Validation chooses, test confirms.** Every threshold and the tracker setting were frozen on
  validation. The sealed test split was then run once, and nothing was changed afterwards.
- **One recipe for all six models.** Same data, split, frame budget and metrics for the
  supervised models (ResNet-18, U-Net, YOLOv8n) and the anomaly detectors (PaDiM, PatchCore,
  EfficientAD).
- **Metrics at three levels.** Frame ranking (AUROC, AP), pixel localisation (AUPRO at 5% and
  30% FPR), and what an operator sees: defect events caught and false alarms per hour, from a
  frame-by-frame replay in camera order.
- **Uncertainty and robustness.** 95% confidence intervals come from resampling whole test
  sequences (bootstrap), and every model is re-scored under 5 image corruptions (dark, bright,
  motion blur, Gaussian noise, low contrast).

<p align="center"><img src="docs/assets/model_comparison.svg" width="100%" alt="Test frame AUROC with 95% CI: YOLOv8n 0.998, U-Net 0.990, ResNet-18 0.821, PaDiM 0.725, PatchCore 0.593, EfficientAD 0.439"></p>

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
- Full table: [`model_comparison.csv`](reports/metrics/model_comparison.csv); per-model
  reports, robustness CSVs and event metrics are in [`reports/metrics/`](reports/metrics).

<p align="center"><img src="docs/assets/robustness.svg" width="100%" alt="Heatmap of test AUROC under clean, dark, bright, motion blur, noise and low contrast conditions for six models; YOLOv8n stays at 0.956 or above"></p>

**Deployed system, alarm level** (YOLOv8n ≥ 0.60, tracker 3 hits in 10 frames, frozen on
validation):

<p align="center"><img src="docs/assets/threshold_tradeoff.svg" width="100%" alt="Validation trade-off: YOLOv8n threshold 0.60 catches 18 of 26 events at 24 false alarms per hour; 0.55 catches 20 at 32 per hour; lower thresholds add false alarms without more events"></p>

The tracker turns frame hits into alarms, so the threshold is chosen on events, not frames.
Below 0.60, two more events cost a third more false alarms, and anything lower only adds false
alarms. 0.60 was frozen before the test split was opened
([recall_options.csv](reports/deploy/recall_options.csv),
[recommended_alarm.yaml](reports/thresholds/recommended_alarm.yaml)).

<p align="center"><img src="docs/assets/alarm_events.svg" width="100%" alt="Validation: 18 of 26 events caught, 3 false alarms. Test: 12 of 20 caught, 5 false alarms. Test holes 12 of 13, test dropped stitches 0 of 7"></p>

| Split | Defect events caught | False alarms | Flagged frames | Report |
|---|---|---|---|---|
| Validation | 18 of 26 (69%) | 3 (about 24 per hour) | 89 of 13,412 | [deploy_report.json](reports/deploy/deploy_report.json) |
| Test | 12 of 20 (60%) | 5 (about 40 per hour) | 265 of 13,399 | [test_replay.json](reports/deploy/test_replay.json) |

**Limits.**
- Holes are caught reliably (10 of 10 on validation, 12 of 13 on test).
- Dropped stitches are the weak spot: 8 of 10 on validation but 0 of 7 on test, where the
  best YOLO score per event sits at 0.42 to 0.52, just under the frozen 0.60 threshold.
  Lowering it on test would be tuning on test, so the number stays as measured.
- Rare types (color deviation, oil stain, distortion) are missed: the dataset has only 10 to
  28 frames of each. That is a data limit, not a threshold choice.
- Dark lighting appears only in validation and test under this split.
- See the [model card](docs/model_card.md).

**Regression gate.** Every pull request and every image push replays a fixed, labelled
validation clip (977 frames, 24 events) through the released ONNX models and compares the
result with [`configs/regression_baseline.json`](configs/regression_baseline.json)
([`regression_gate.py`](scripts/evaluation/regression_gate.py)); the bars are in
[CI/CD](#cicd). The test split is never used by CI.

## Design decisions

| Decision | Why | Evidence |
|---|---|---|
| Two-stage pipeline: YOLOv8n screens, U-Net outlines | The detector is the most robust screen and is fast; the pixel model runs only on 1 to 2% of frames | [model comparison](#evaluation), [latency](#performance) |
| Alarms from an event tracker, not single frames | One noisy frame should not stop a line; 3 hits in 10 frames cuts false alarms, critical defects still fire at once | [threshold trade-off](#evaluation) |
| Split by recording condition | Frames of one recording are near-duplicates; a random split would leak and inflate every number | [split.md](reports/data_qa/split.md) |
| Thresholds frozen on validation, test read once | Test numbers stay an honest estimate, including the weak ones (dropped stitches 0 of 7) | [test_replay.json](reports/deploy/test_replay.json) |
| ONNX Runtime, no PyTorch in the image | 300 MB CPU image, same graph on CPU and CUDA, parity checked to 1e-6 | [deploy_report.json](reports/deploy/deploy_report.json) |
| Models versioned apart from code | Images rebuild on every merge; weights change only through a release that passes the regression gate | [CI/CD](#cicd) |

## Docker

Both ONNX models and the frozen setting are baked into one self-contained image: no volumes,
no downloads at start, no PyTorch. There are two images, CPU and GPU. Each is published to two
registries, Docker Hub and GitHub (GHCR), as identical copies: pull from whichever you prefer.

| Image | Docker Hub | GitHub Container Registry | Size |
|---|---|---|---|
| CPU | [`bmaged23/visioninspect:cpu`](https://hub.docker.com/r/bmaged23/visioninspect/tags?name=cpu) | [`ghcr.io/bmaged23/visioninspect:cpu`](https://github.com/bmaged23/industrial-visual-inspection-platform/pkgs/container/visioninspect) | about 300 MB |
| NVIDIA GPU (CUDA 12, driver 525+) | [`bmaged23/visioninspect:gpu`](https://hub.docker.com/r/bmaged23/visioninspect/tags?name=gpu) | [`ghcr.io/bmaged23/visioninspect:gpu`](https://github.com/bmaged23/industrial-visual-inspection-platform/pkgs/container/visioninspect) | about 2.2 GB |

```bash
docker run --rm -p 8000:8000 bmaged23/visioninspect:cpu
docker run --rm --gpus all -p 8000:8000 bmaged23/visioninspect:gpu   # NVIDIA Container Toolkit

curl localhost:8000/ready      # {"ready":true,"mode":"pipeline"}
curl localhost:8000/version    # model version + the execution providers actually in use
```

| Tag | What it is |
|---|---|
| `cpu`, `gpu` | Latest build of `main` |
| `X.Y.Z-cpu`, `X.Y.Z-gpu` | Release `vX.Y.Z` (immutable) |
| `sha-<commit>-cpu`, `sha-<commit>-gpu` | Exact commit, for pinning and rollback |

| Variable | Default | Meaning |
|---|---|---|
| `VI_PROVIDERS` | CPU, or CUDA then CPU in the `gpu` image | ONNX Runtime execution providers, in order |
| `VI_THREADS` | all cores | ONNX Runtime intra-op threads |
| `VI_RATE_PER_MIN` | `6000` | Per-client rate limit |
| `VI_MAX_UPLOAD_MB`, `VI_TIMEOUT_S` | service defaults | Largest accepted frame, per-request timeout |
| `VI_DEPLOY`, `VI_YOLO_ONNX`, `VI_UNET_ONNX` | baked-in paths | Override the setting or the models |

Mount `/data` to keep the alarm log (SQLite) across restarts. The GPU image pins
onnxruntime-gpu 1.22 (CUDA 12): newer builds ship CUDA 13 and silently fall back to CPU on
older drivers, and a GPU image started without a GPU drops to CPU with a warning instead of
crashing. Images carry OCI labels (source, revision, licenses, model version).

**Build it yourself, or run the full stack** (API, operator dashboard, Prometheus, Grafana;
profile `mlops` adds MLflow, Postgres and Airflow):

```bash
gh release download models-v1.0.0 -p '*.onnx' -D artifacts/deploy
docker build -f deploy/Dockerfile.deploy -t visioninspect:cpu .
deploy/smoke_test.sh visioninspect:cpu example_defect_1.png      # the same check CI runs

docker compose -f deploy/compose.yaml up -d --build
```

More in the [image overview](deploy/README.md), which is also the Docker Hub page. The ONNX
models and the model card are on the Hugging Face Hub:
[bola23/visioninspect-fabric-defects](https://huggingface.co/bola23/visioninspect-fabric-defects).

## API

FastAPI, with interactive OpenAPI docs at `/docs`. A stream is a camera line: send its frames in
order with the same `stream_id`, and the tracker keeps state per stream.

| Endpoint | Purpose |
|---|---|
| `POST /inspect` | One frame (`file`, `stream_id`, `frame_index`): YOLOv8n boxes, U-Net outlines, alarms |
| `POST /streams/{id}/close` | End a stream; returns its events |
| `GET /events` | Recent alarms (`limit`, `severity`, `sequence_id` filters) |
| `GET /health`, `GET /ready` | Liveness; models loaded |
| `GET /version` | Model version and active execution providers |
| `GET /metrics` | Prometheus: request latency, flagged frames, confirmed events, drift PSI |

```bash
curl -F "file=@example_defect_1.png;type=image/png" -F stream_id=line-1 -F frame_index=0 \
     localhost:8000/inspect
```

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

A real response for `example_defect_1.png` from the model release, trimmed. From Python, a
camera loop is a few lines:

```python
import cv2, requests

cap = cv2.VideoCapture("line1.mp4")  # or a camera index
for i in range(int(cap.get(cv2.CAP_PROP_FRAME_COUNT))):
    ok, frame = cap.read()
    png = cv2.imencode(".png", cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))[1].tobytes()
    r = requests.post(
        "http://localhost:8000/inspect",
        files={"file": ("f.png", png, "image/png")},
        data={"stream_id": "line-1", "frame_index": i},
    ).json()
    if any(a["type"] == "event_confirmed" for a in r["alerts"]):
        print(f"frame {i}: defect alarm", r["regions"])
```

Uploads are size-limited, requests are rate-limited per client and time out, and every
request is counted in `/metrics` by endpoint and status.

## Performance

<p align="center"><img src="docs/assets/latency.svg" width="100%" alt="p50 latency per frame. GTX 1660 Ti CUDA: YOLOv8n 7.0 ms, U-Net 25.3 ms. Same laptop CPU: YOLOv8n 46.6 ms, U-Net 257.7 ms. 30 fps budget is 33 ms"></p>

| Hardware (ONNX Runtime) | YOLOv8n per frame | U-Net per flagged frame |
|---|---|---|
| GTX 1660 Ti laptop GPU (CUDA) | 7.0 ms (p95 10.5 ms) | 25.3 ms |
| Same laptop, CPU | 46.9 ms | 254 ms |
| Kaggle 4-core CPU | 102 ms | 603 ms |

Served end to end on the laptop GPU (`POST /inspect`, PNG upload over HTTP), the API held
30 fps for 10 minutes: 18,001 requests, 0 errors, model time 15.6 ms on average
([reports/deploy/laptop_gpu](reports/deploy/laptop_gpu)). ONNX matches PyTorch: YOLO score
difference below 1e-6 with identical boxes, U-Net map difference 3e-6.

## CI/CD

<p align="center"><img src="docs/assets/cicd.svg" width="100%" alt="CI on every pull request: Ruff, tests, smoke training of all six models, model regression gate, image tests with Trivy. CD on main and tags: fetch models from the release, build CPU and GPU images, smoke test and Trivy, publish to Docker Hub and GHCR, Hugging Face on tags"></p>

| Gate | Pass bar | Where |
|---|---|---|
| Lint | `ruff check` and `ruff format --check`, zero findings | every PR |
| Tests | 100% pass (unit + integration on a synthetic dataset) | every PR |
| Smoke training | all six models train a few steps on CPU | every PR |
| Model regression | on a fixed labelled validation clip versus the models-v1.0.0 baseline: at most 1 fewer defect event caught, at most 1 more false alarm, frame AUROC drop ≤ 0.005, AP drop ≤ 0.01, ONNX score drift ≤ 1e-4 (same models), CPU pipeline p50 ≤ 120 ms | every PR and before every image push |
| Images | build, start, answer `/ready` and `POST /inspect` | every PR (stand-in models), CD (real models) |
| Security | no fixable CRITICAL CVE (Trivy) | every PR and every pushed image |

Code and models are versioned separately: images are rebuilt from the code on every merge,
and the weights come from a GitHub Release (`MODEL_RELEASE`, default `models-v1.0.0`). GPU
latency is measured on real hardware (`scripts/deployment/benchmark_onnx.py`), since CI
runners have no GPU.

## Develop and reproduce

```bash
make setup && make test            # uv; unit + integration tests on a synthetic dataset
make smoke                         # trains all six models for a few steps on CPU
```

Step by step (each script documents its arguments, see [scripts/](scripts/README.md)):

```bash
python scripts/data/build_index.py                     # index the 9.2 GB zip remotely
python scripts/data/make_split.py                      # group split + manifest
python scripts/training/train.py --model yolov8n --data TSfabrics.zip
python scripts/evaluation/evaluate_streams.py --model yolov8n --run runs/yolov8n/seed42 ...
python scripts/evaluation/sweep_alarm_thresholds.py ...  # alarm setting on validation
python scripts/deployment/build_deployment.py ...        # ONNX export, parity, val replay
python scripts/deployment/evaluate_on_test.py ...        # one sealed-test run
python scripts/deployment/render_demo.py ...             # the demo above
python scripts/docs/make_readme_figures.py               # the animated figures, from reports/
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
├── scripts/             CLI entry points: data/ training/ evaluation/ deployment/ docs/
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
| Testing | 77 tests: metrics, splits, tracker, ONNX parity, API, end-to-end replay on synthetic data |
| CI/CD | `ci.yml` gates every PR; `cd.yml` ships smoke-tested CPU/GPU images to Docker Hub and GHCR on main and tags |
| Serving | ONNX Runtime (CUDA or CPU), rate limiting, upload limits, timeouts, health/readiness probes |
| Observability | Prometheus metrics (latency, flagged frames, alarms, drift PSI), Grafana dashboard, alert rules |
| MLOps | MLflow registry with release gates and rollback, Airflow retraining DAG, run provenance |
| Release | Tag `vX.Y.Z`: versioned images on Docker Hub and GHCR, models + model card on Hugging Face |

## Data and license

[TSFabrics](https://doi.org/10.6084/m9.figshare.29573381), Ni et al. (2026), CC BY 4.0:
93,196 frames, 22 sequences, 7 defect types with pixel masks. Annotation issues found and the
cleaning rule applied are documented in [reports/data_qa](reports/data_qa/README.md).
Project status and decisions: [STATUS.md](STATUS.md).

Code: [MIT](LICENSE). Trained models: CC BY 4.0, derived from TSFabrics; please credit the
dataset authors when you use them.
