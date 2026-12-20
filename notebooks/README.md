# notebooks

Thin Kaggle/Colab notebooks that call the scripts in order; all logic lives in `src/` and
`scripts/`, so the notebooks never drift from the tested code.

| Notebook | Step |
|---|---|
| `00_data_qa.ipynb` | Download, index, mask audit, split |
| `01_supervised.ipynb` | ResNet-18, U-Net, YOLOv8n training |
| `02_anomaly.ipynb` | PaDiM, PatchCore, EfficientAD |
| `03_eval.ipynb` | Validation leaderboard and event metrics |
| `04_robustness.ipynb` | Corruption evaluation |
| `05_export_benchmark.ipynb` | ONNX export and latency |
| `06_video_demo.ipynb` | Annotated video replay |
| `07_release_checks.ipynb` | Release evidence check |
