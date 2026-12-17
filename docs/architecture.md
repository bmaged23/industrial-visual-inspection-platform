# Architecture

```
TSfabrics.zip ──► data/archive.py (index, no pixels) ──► data/split.py (group split)
                     │                                        │
                     ▼                                        ▼
              data/frames.py (decode) ──► data/loaders.py (letterbox, valid mask, aug)
                                              │
            ┌─────────────────────────────────┼──────────────────────────────┐
            ▼                                 ▼                              ▼
  supervised (training.py)        anomaly (models/anomaly.py,        YOLO (models/yolo.py)
  ResNet-18, U-Net                anomalib_adapter.py)
            └──────────────► val_scores.parquet + summary.json ◄─────────────┘
                                              │
            calibration.py (validation-only thresholds) ──► configs/thresholds.yaml
                                              │
  evaluation/ (frame + event metrics, bootstrap, leaderboard, gates) ──► reports/metrics
                                              │
  robustness.py (corruptions) ──► export.py (ONNX, parity, benchmark)
                                              │
  inference.Predictor (shared contract) ──► postprocess.py ──► events.EventTracker ──► AlertSink
            │                                                       │
            ├── video.py (ordered replay / camera, MP4)            JSONL + SQLite
            └── api/app.py (FastAPI) ──► /metrics ──► Prometheus ──► Grafana
                         ▲
                    dashboard.py
```

Compute routing: code, tests and the Docker stack run on the laptop or in CI; full dataset
QA and CPU jobs on Kaggle CPU; training on Colab GPU with Kaggle GPU as fallback. Notebooks
only orchestrate the scripts.

The test split is read only by the final locked evaluation; no script in `scripts/` that
trains, calibrates or ranks touches it.
