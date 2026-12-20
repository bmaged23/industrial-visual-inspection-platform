# Status

Values: DONE / IN PROGRESS / FAILED / BLOCKED / NOT STARTED.

Updated 2026-12-18. All six models are trained on TSFabrics (Kaggle) and evaluated on the full
validation split (13,412 frames, cleaned labels) and once on the sealed test split (13,399 frames,
6 sequences), clean and under five moderate corruptions. Every threshold was frozen on validation.
Comparison page: https://claude.ai/artifact/EGiTvXpa2qdQh6Kc6axsYL ; numbers in
`reports/metrics/model_comparison.csv` and `reports/metrics/<model>_*`.

## Results (real data)

| Model | Val AUROC | Val AP | Test AUROC [95% CI] | Test AP | Test AUPRO@5% | Worst-corruption test AUROC |
|---|---|---|---|---|---|---|
| ResNet-18 | 0.9171 | 0.8400 | 0.8211 [0.406, 1.000] | 0.7607 | n/a | 0.5447 |
| PaDiM | 0.8495 | 0.3449 | 0.7253 [0.282, 0.899] | 0.4169 | 0.4900 | 0.6234 |
| U-Net | 0.8111 | 0.5724 | 0.9904 [0.986, 0.996] | 0.9514 | 0.9595 | 0.7398 |
| EfficientAD | 0.3373 | 0.0092 | 0.4394 [0.234, 0.757] | 0.0238 | 0.0000 | 0.3503 |
| PatchCore | 0.4209 | 0.0106 | 0.5934 [0.252, 0.849] | 0.0306 | 0.0523 | 0.4228 |
| YOLOv8n | 0.9102 | 0.7755 | 0.9983 [0.996, 0.999] | 0.9372 | n/a | 0.9562 |

Deployed setting (picked on validation only; `configs/deploy.yaml`, `reports/thresholds/`,
`reports/deploy/deploy_report.json`): YOLOv8n screens every frame (box confidence >= 0.60), the
event tracker raises an alarm after 3 detections within 10 frames (link distance 200 px), and
U-Net outlines defects on flagged frames only. Whole-validation replay of the ONNX pipeline:
18 of 26 defect events caught, 3 false events (about 24 per hour), 89 of 13,412 frames flagged.
ONNX matches PyTorch (YOLO score diff < 1e-6, same boxes; U-Net map diff 3e-6). Kaggle 4-core
CPU: YOLOv8n ONNX p50 102 ms (about 9.5 fps), U-Net ONNX 600 ms on flagged frames, so 30 fps
needs a GPU or a faster CPU runtime.

Earlier findings (the first two are now addressed by the deployed setting):
- The 95%-recall image-threshold rule picks thresholds that are far too low (YOLOv8n: 0.0, since
  some defect frames get no box). On test, YOLOv8n flags every frame and U-Net/PaDiM about half
  of normal frames; every model but ResNet-18 raises 130-490 false events per minute. Ranking metrics are not
  affected. Thresholds and post-processing must be re-chosen on validation (e.g. a false-alarm
  budget) before any deployment decision on alarms.
- Supervised models score much higher on test than on validation; validation is the
  conservative estimate. Test has only 6 sequences, so intervals are wide for weaker models.
- PatchCore and EfficientAD are near or below chance on both splits.
- Motion blur is the weakest corruption for every model.

| Milestone | Status | Evidence or next step |
|---|---|---|
| M1.1 Dataset verification | DONE | `reports/data_qa/`: MD5 verified, 100,447 PNGs decoded, label cleaning rule approved and applied |
| M1.2 Manifest and split | IN PROGRESS | `configs/split.yaml` proposed. Freeze after M1.1. Left: near-duplicate check, DVC |
| M1.3 Shared loaders | IN PROGRESS (code done) | `data/loaders.py`, `data/frames.py`, YOLO boxes in `localization.py`; `tests/unit/test_models.py` |
| M1.4–M1.5 Supervised models | DONE | Trained on Kaggle T4 (ResNet-18, U-Net, YOLOv8n), with GPU-budget caps on training frames and epochs; see the comparison page |
| M2 Anomaly models | DONE | PaDiM (CPU, all 63,627 normals), PatchCore (coreset of 999 frames), EfficientAD (10k steps, raw scores). PatchCore and EfficientAD near chance |
| M3 Localization, severity, events | IN PROGRESS (code done) | `postprocess.py`, `events.py`, `render.py`; tests for empty, multi-component, overlapping, full-frame masks, cutline-only frames, coordinate roundtrip, tracker. Left: ground-truth event annotation protocol and manual verification |
| M4 Evaluation | DONE | Val + sealed test for all six models (`reports/metrics/`). Alarm thresholds and tracker re-picked on validation against a false-alarm budget (`reports/thresholds/`) |
| M5 Robustness | DONE | Five moderate corruptions on test for all six models (`reports/metrics/<model>_test_robustness.csv`) |
| M6 Optimization and video | IN PROGRESS | YOLOv8n + U-Net exported to ONNX on Kaggle (`scripts/deployment/build_deployment.py`, vi-deploy output `artifacts/deploy/`), parity and CPU speed in `reports/deploy/`. Left: speed on the target hardware (GPU / OpenVINO), video demo |
| M7.1 API and dashboard | IN PROGRESS (code done) | `api/app.py` (POST /inspect runs the deployed pipeline per camera stream), `pipeline.py`, `api/worker.py`, `dashboard.py`; tests pass |
| M7.2 Docker and Compose | IN PROGRESS | `deploy/`. Not built yet: the cloud sandbox has no Docker. CI builds and smoke-runs the image |
| M7.3 CI/CD | DONE | `ci.yml` on every PR (lint, tests, smoke train of all six models, research and deploy image build + smoke test, Trivy). `cd.yml` on main and version tags: CI, then CPU and GPU deploy images with the real models, smoke-tested and scanned, pushed to GHCR; Hugging Face on tags |
| M7.4 MLflow, Airflow, rollback | IN PROGRESS (code done) | `tracking.py` (registry requires gates and a named approver, rollback), `dags/retrain_pipeline.py`, compose `mlops` profile |
| M7.5–M7.6 Reliability, soak | NOT STARTED | `scripts/deployment/soak_test.py` written; needs the running stack |
| M7.7–M7.8 Publication, demo video | NOT STARTED | `scripts/deployment/release_checklist.py` dry run only. Needs owner approval and license checks |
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
