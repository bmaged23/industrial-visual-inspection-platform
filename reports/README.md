# reports

Every number in the README and the model card comes from a file here, produced by the script
named next to it.

| Folder | Contents | Produced by |
|---|---|---|
| `data_qa/` | Inventory, mask audit, pixel check, split summary, label-cleaning decision | `scripts/data/*`, `kaggle/pixel_qa.py` |
| `metrics/` | Per-model validation and test metrics, event metrics, robustness under 5 corruptions; `model_comparison.csv` joins them | `scripts/evaluation/evaluate_streams.py`, `build_leaderboard.py` |
| `thresholds/` | Threshold and tracker sweeps on validation and the recommended alarm setting | `scripts/evaluation/sweep_alarm_thresholds.py` |
| `deploy/` | ONNX parity and speed, validation replay, missed-event analysis, sealed-test replay | `scripts/deployment/build_deployment.py`, `evaluate_on_test.py`, `scripts/evaluation/analyze_missed_events.py` |
| `deploy/laptop_gpu/` | GTX 1660 Ti ONNX benchmark (GPU and CPU), 10-minute 30 fps API soak log and Prometheus dump | `scripts/deployment/benchmark_onnx.py`, `soak_test.py` |
| `regression/` | Model regression gate report (CI artifact, not committed) | `scripts/evaluation/regression_gate.py` |
| `kaggle/` | Per-kernel thresholds and leaderboards as written on Kaggle | `kaggle/runner.py` |
