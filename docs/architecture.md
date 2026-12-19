# Architecture

## Package layout (`src/visioninspect`)

| Package | Role | Key modules |
|---|---|---|
| `data` | Read TSFabrics (local or remote zip), clean labels, split by recording condition, load frames | `archive.py`, `cleaning.py`, `split.py`, `frames.py`, `loaders.py`, `synthetic.py` (test fixture) |
| `models` | The six model families behind one prediction contract | `supervised.py` (ResNet-18, U-Net), `yolo.py`, `anomaly.py` (PaDiM, PatchCore), `anomalib_adapter.py` (EfficientAD), `contract.py` |
| `training` | Training loop, early stopping, validation-only threshold calibration | `trainer.py`, `calibration.py` |
| `inference` | Backends (PyTorch, ONNX, YOLO), ONNX export and parity, the deployed pipeline, video replay | `backends.py`, `onnx_export.py`, `pipeline.py`, `video_replay.py` |
| `postprocessing` | Maps to regions and severity, event tracker and alarms, overlays | `regions.py`, `localization.py`, `event_tracker.py`, `overlays.py` |
| `evaluation`, `metrics` | Frame, pixel (AUPRO) and event metrics, bootstrap CIs, robustness, deployed-pipeline replay | `events.py`, `bootstrap.py`, `leaderboard.py`, `robustness.py`, `deployment.py`, `metrics/*` |
| `serving` | FastAPI inference service, worker with back-pressure, operator dashboard | `app.py`, `worker.py`, `dashboard.py` |
| `mlops` | Model registry with release gates and rollback (MLflow), drift monitoring, run provenance | `registry.py`, `drift.py`, `provenance.py` |

## Data and model flow

```
TSfabrics.zip ──► data/archive (index, no pixels) ──► data/split (group split, seed 42)
                        │                                     │
                        ▼                                     ▼
                 data/frames (decode) ──► data/loaders (letterbox, augmentation)
                                              │
          ┌───────────────────────────────────┼─────────────────────────────────┐
          ▼                                   ▼                                 ▼
  ResNet-18, U-Net (training)      PaDiM, PatchCore, EfficientAD        YOLOv8n (Ultralytics)
          └───────────────► validation scores ◄─────────────────────────────────┘
                                              │
         training/calibration (validation-only thresholds) ──► configs/thresholds.yaml
                                              │
  evaluation (frame + event metrics, bootstrap CIs, 5 corruptions) ──► reports/metrics
                                              │
  alarm-threshold + tracker sweep on validation ──► configs/deploy.yaml
                                              │
  inference/onnx_export (parity < 1e-5) ──► inference/pipeline
          YOLOv8n every frame ─► U-Net on flagged frames ─► postprocessing/event_tracker ─► alarms
                                              │
                serving/app (POST /inspect) ──► /metrics ──► Prometheus ──► Grafana
```

## Rules the code enforces

- The test split is read only by the final locked evaluations (`evaluate_streams.py --split
  test`, `evaluate_on_test.py`); nothing that trains, calibrates or picks a threshold reads it.
- Whole recording conditions stay in one split, so near-identical frames never leak.
- Kaggle kernels embed the commit they run and rebuild the manifest, and stop if the split
  does not reproduce exactly.

Compute routing: code, tests and the Docker image build run locally or in CI; training ran on
Kaggle T4 GPUs; full-dataset evaluation on Kaggle CPU sessions; serving on the target GPU.
