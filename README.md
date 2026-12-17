# VisionInspect

Fabric defect detection, localization and inspection for continuous textile footage, built to the
[implementation specification](docs/spec/VisionInspect_Implementation_Specification_Hybrid_Compute.pdf).

**Early stage.** The full pipeline is implemented and tested on a synthetic fixture: data index and
split, loaders, six model trainers, calibration, localization and events, evaluation, robustness,
ONNX export, video, API, dashboard, Docker/Compose, CI/CD, MLflow/Airflow and Kaggle notebooks.
**No model has been trained on TSFabrics yet.** See [STATUS.md](STATUS.md) and
[docs/architecture.md](docs/architecture.md).

## Setup

```bash
make setup      # needs uv
make test
make inventory  # indexes the dataset remotely, about 14 MB of traffic
make split      # writes the manifest and the proposed split
make setup-all  # adds torch, ultralytics, anomalib, onnxruntime, fastapi
make smoke      # trains every model for a few steps on synthetic data (CPU)
```

Train on the real data (GPU recommended; see `notebooks/` for Kaggle/Colab):

```bash
python scripts/train.py --model unet --data /path/TSfabrics.zip   # resnet18 unet yolov8n padim patchcore efficientad
python scripts/calibrate.py --model unet --run runs/unet/seed42
python scripts/evaluate.py
python scripts/video.py --model unet --checkpoint runs/unet/seed42/best.pt --data ... \
    --manifest data/manifest.parquet --sequence T1_S164_I36_1 --out reports/video/demo.mp4
docker compose -f deploy/compose.yaml up -d --build    # API :8000, dashboard :8501, Grafana :3000
```

`scripts/download.py --dest DIR` fetches the full 9.2 GB archive and verifies its MD5.

## Data

TSFabrics, Ni et al. (2026), CC BY 4.0,
[doi:10.6084/m9.figshare.29573381](https://doi.org/10.6084/m9.figshare.29573381). Known annotation
problems are listed in [reports/data_qa](reports/data_qa/README.md).
