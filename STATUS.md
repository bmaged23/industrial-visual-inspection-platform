# Status

Values: DONE / IN PROGRESS / FAILED / BLOCKED / NOT STARTED

| Milestone | Status | Evidence or next step |
|---|---|---|
| M1.1 Dataset verification | IN PROGRESS | `reports/data_qa/`. Left: MD5, image decode, cutline masks, 30-frame review, 30 FPS clip |
| M1.2 Manifest and split | IN PROGRESS | `configs/split.yaml` is proposed. Freeze after M1.1. Left: near-duplicate check, DVC |
| M1.3 Shared loaders | NOT STARTED | |
| M1.4 to M1.5 Supervised models | NOT STARTED | |
| M2 Anomaly models | NOT STARTED | |
| M3 Localization and severity | IN PROGRESS | `localization.py` with tests. Left: events, alerts, rendering |
| M4 Evaluation | IN PROGRESS | AUPRO and selection score with tests. Left: everything else |
| M5 Robustness | NOT STARTED | |
| M6 Optimization and video | NOT STARTED | |
| M7 MLOps and deployment | IN PROGRESS | Lint and test workflow only |

## Constraints

- The WSL disk is on a C: drive with about 4 GB free. Do not put the dataset, PyTorch or Docker
  images there until space is freed. Full data work goes to Kaggle CPU.
- The project has no LICENSE yet; the owner needs to choose one.
