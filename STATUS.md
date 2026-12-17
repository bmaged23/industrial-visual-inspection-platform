# Status

Values: DONE / IN PROGRESS / FAILED / BLOCKED / NOT STARTED.

"Code done" means implemented and tested on the **synthetic** fixture (`data/synthetic.py`) on a
CPU cloud sandbox. No model has been trained on TSFabrics yet, so no milestone that needs real
results is DONE. Numbers from smoke runs are not results and must never be reported.

| Milestone | Status | Evidence or next step |
|---|---|---|
| M1.1 Dataset verification | IN PROGRESS | `reports/data_qa/`. Left: MD5, image decode, cutline masks, 30-frame review, 30 FPS clip (needs the 9.2 GB zip on Kaggle CPU) |
| M1.2 Manifest and split | IN PROGRESS | `configs/split.yaml` proposed. Freeze after M1.1. Left: near-duplicate check, DVC |
| M1.3 Shared loaders | IN PROGRESS (code done) | `data/loaders.py`, `data/frames.py`, YOLO boxes in `localization.py`; `tests/unit/test_models.py` |
| M1.4–M1.5 Supervised models | BLOCKED (code done) | `scripts/train.py` for resnet18, unet, yolov8n; smoke runs pass on CPU. Full training needs GPU (Kaggle/Colab) and the dataset |
| M2 Anomaly models | BLOCKED (code done) | PaDiM and PatchCore native (`models/anomaly.py`), EfficientAD via Anomalib 2.9 (`models/anomalib_adapter.py`); smoke runs pass. Full fits need GPU and data |
| M3 Localization, severity, events | IN PROGRESS (code done) | `postprocess.py`, `events.py`, `render.py`; tests for empty, multi-component, overlapping, full-frame masks, cutline-only frames, coordinate roundtrip, tracker. Left: ground-truth event annotation protocol and manual verification |
| M4 Evaluation | BLOCKED (code done) | `evaluation/`, `scripts/evaluate.py`, `scripts/calibrate.py`; needs real model outputs |
| M5 Robustness | BLOCKED (code done) | `robustness.py`, `scripts/corrupt.py`; needs candidates |
| M6 Optimization and video | BLOCKED (code done) | ONNX export + parity tested (U-Net, max map diff < 1e-3), `scripts/benchmark.py`, `scripts/video.py`. TensorRT/OpenVINO not attempted. Needs trained winner and target hardware |
| M7.1 API and dashboard | IN PROGRESS (code done) | `api/app.py`, `api/worker.py`, `dashboard.py`; API, backpressure and degraded-state tests pass |
| M7.2 Docker and Compose | IN PROGRESS | `deploy/`. Not built yet: the cloud sandbox has no Docker. CI builds and smoke-runs the image |
| M7.3 CI/CD | IN PROGRESS | `ci.yml` (lint, tests, smoke train of all six models, Docker build, Trivy), `release.yml` (Docker Hub, attestations, production approval). Needs DOCKERHUB secrets |
| M7.4 MLflow, Airflow, rollback | IN PROGRESS (code done) | `tracking.py` (registry requires gates and a named approver, rollback), `dags/retrain_pipeline.py`, compose `mlops` profile |
| M7.5–M7.6 Reliability, soak | NOT STARTED | `scripts/soak_test.py` written; needs the running stack |
| M7.7–M7.8 Publication, demo video | NOT STARTED | `scripts/publish.py` dry run only. Needs owner approval and license checks |
| Notebooks 00–07 | IN PROGRESS | `notebooks/`; call the scripts. Not yet run on Kaggle/Colab |

## Deviations from the spec

- PaDiM and PatchCore are implemented natively in PyTorch with torchvision backbones instead of
  Anomalib, because Anomalib's timm backbones download from the Hugging Face Hub, which the
  development sandbox cannot reach. Same algorithms and defaults (layers, 100 dims, coreset 0.1).
  EfficientAD uses Anomalib. Revisit once real runs exist.
- Image scores for PaDiM/PatchCore are max-pixel distance after Gaussian smoothing (sigma 4).

## Constraints

- The WSL disk is on a C: drive with about 4 GB free. Do not put the dataset, PyTorch or Docker
  images there until space is freed. Full data work goes to Kaggle CPU.
- The project has no LICENSE yet; the owner needs to choose one.
- Kaggle access from the cloud sandbox needs the environment "industrial-visual-inspection-platform"
  with a Kaggle API token saved as a network secret.
