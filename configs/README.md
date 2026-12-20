# configs

| File | What it holds |
|---|---|
| `data.yaml` | Dataset source (Figshare DOI, URL, size, MD5, license) and the split fractions and seed |
| `split.yaml` | The frozen group split: which recording conditions are in train, validation and test |
| `models/<model>.yaml` | Training recipe per model: input size, epochs, patience, batch size, selection metric |
| `thresholds.yaml` | Per-model image and pixel thresholds frozen on validation (`scripts/training/calibrate_thresholds.py`) |
| `deploy.yaml` | The deployed setting: YOLOv8n threshold, U-Net outline threshold, event tracker |
| `gates.yaml` | Release gates a model must pass before promotion (`src/visioninspect/mlops/registry.py`) |

Every threshold here was chosen on validation. The test split is only read by the final, locked
evaluations.
