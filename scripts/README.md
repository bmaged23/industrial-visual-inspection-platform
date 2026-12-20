# scripts

Command-line entry points, one per pipeline step, grouped by stage. Every script has a usage
example in its docstring (`python scripts/<stage>/<name>.py --help`). Run them from the
repository root; the library code they call lives in `src/visioninspect/`.

## data: dataset access, QA and split

| Script | What it does |
|---|---|
| `download_dataset.py` | Downloads the 9.2 GB TSFabrics archive with resume and verifies its MD5 |
| `build_index.py` | Indexes every frame and cross-checks labels against masks, reading the zip remotely (about 14 MB) |
| `audit_masks.py` | Decodes every defect mask and lists annotation problems |
| `make_split.py` | Assigns whole recording conditions to train/val/test (seed 42) and writes the manifest |
| `render_data_overview.py` | Data overview video, one segment per class, masks overlaid (train/val only) |
| `fetch_frames.py` | Copies a window of one sequence to a folder, for demos and soak tests |

## training: models and validation thresholds

| Script | What it does |
|---|---|
| `train.py` | Trains one of the six models on the frozen split (`--smoke` for a tiny synthetic run) |
| `calibrate_thresholds.py` | Freezes image and pixel thresholds on validation |
| `rescore_validation.py` | Re-scores a trained model on the full validation split after a label-cleaning change |
| `finish_yolo_run.py` | Completes the scoring of a YOLO run whose session ended early |

## evaluation: comparison, events, robustness, alarm tuning

| Script | What it does |
|---|---|
| `build_leaderboard.py` | Frame-level AUROC/AP with sequence-bootstrap CIs for every model (validation) |
| `evaluate_streams.py` | Ordered-stream evaluation: event metrics and the five corruptions, val or sealed test |
| `sweep_alarm_thresholds.py` | Picks the alarm threshold and tracker setting on validation against a false-alarm budget |
| `analyze_missed_events.py` | Which validation events are missed and what more recall would cost |
| `render_corruptions.py` | Before/after images of every corruption, for inspection |
| `benchmark_latency.py` | Batch-1 latency of a PyTorch or ONNX model on real frames |
| `regression_gate.py` | CI model regression gate: replays a fixed validation clip, fails on regressions versus the baseline |

## deployment: export, checks, serving, publishing

| Script | What it does |
|---|---|
| `export_onnx.py` | Exports one model to ONNX with a PyTorch parity check |
| `build_deployment.py` | Exports YOLOv8n + U-Net, checks parity and speed, replays the deployed pipeline on validation |
| `evaluate_on_test.py` | Runs the frozen deployed setting once on the sealed test split and renders demo videos |
| `benchmark_onnx.py` | Speed of the deployed ONNX models on the local GPU or CPU, no dataset needed |
| `render_demo.py` | Replays the whole sealed test split through the deployed pipeline into the README demo (MP4 + looping GIF) |
| `replay_video.py` | Replays a sequence, video file or camera through a model, writing an annotated MP4 |
| `soak_test.py` | Sustained 30 fps load against the running API, logged per minute |
| `release_checklist.py` | Checks that the evidence for a release exists (dry run) |
| `publish_huggingface.py` | Uploads the models, model card and demo Space (run by `.github/workflows/cd.yml`) |
| `make_standin_models.py` | Tiny ONNX models with the deployed layout, so CI can build and smoke-test the image |

## docs: README figures

| Script | What it does |
|---|---|
| `make_readme_figures.py` | Draws the README's animated SVG figures (architecture, CI/CD, results, latency) from the committed reports |

Kaggle kernels call these same scripts through `kaggle/runner.py`.
