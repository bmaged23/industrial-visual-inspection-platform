"""Stage runner executed inside Kaggle kernels (built by kaggle/build_kernels.py).

Stages
  data      CPU. Download + MD5, inventory, split, mask audit, full pixel decode, review sheets,
            then a tiny real-data dry run of every model so GPU sessions never hit a code bug.
  padim     CPU. Full PaDiM fit on all normal training frames, then calibration.
  gpu_sup   GPU. ResNet-18, U-Net, YOLOv8n, then calibration.
  gpu_anom  GPU. PatchCore, EfficientAD, then calibration.
  eval      CPU. Gather runs, finish YOLO scoring, calibrate, evaluate on validation.
  post      CPU. Per model (VI_MODELS): pixel threshold, ordered event replay, corruption
            robustness, CPU benchmark, ONNX export + parity. One kernel per model in parallel.
  final     CPU. Merge post outputs, re-rank with event + speed metrics, demo video.

Everything under /kaggle/working/vi/{runs,reports,data,configs} becomes the kernel output.
Large scratch (YOLO/Anomalib frame folders, ImageNette) goes to VI_SCRATCH, which is not saved.
The test split is never read by any stage.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WORK = Path("/kaggle/working") if Path("/kaggle").exists() else REPO.parent
SCRATCH = Path(os.environ.setdefault("VI_SCRATCH", "/tmp/vi_scratch"))
SEED = 42
LOG = []
os.environ.setdefault("PYTHONUNBUFFERED", "1")  # child output reaches the Kaggle log live


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG.append(line)


def run(*args, check=True):
    log("$ " + " ".join(map(str, args)))
    t = time.time()
    r = subprocess.run([str(a) for a in args], cwd=REPO, env=os.environ.copy())
    log(f"exit {r.returncode} after {time.time() - t:.0f}s")
    if check and r.returncode:
        raise SystemExit(f"command failed: {args}")
    return r.returncode


def py(script, *args, check=True):
    return run(sys.executable, f"scripts/{script}.py", *args, check=check)


def pip_install(*pkgs):
    """Install extras without letting pip replace Kaggle's CUDA torch build."""
    keep = REPO.parent / "constraints.txt"
    frozen = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True
    ).stdout
    keep.write_text(
        "\n".join(
            ln
            for ln in frozen.splitlines()
            if ln.split("==")[0].lower() in {"torch", "torchvision"}
        )
        + "\n"
    )
    run(sys.executable, "-m", "pip", "install", "-q", "-c", keep, *pkgs)


def environment():
    import torch

    du = shutil.disk_usage(WORK)
    info = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.cuda.is_available(),
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "cpus": os.cpu_count(),
        "work_free_gb": round(du.free / 1e9, 1),
        "scratch_free_gb": round(shutil.disk_usage("/tmp").free / 1e9, 1),
        "git_sha": os.environ.get("VI_GIT_SHA"),
    }
    log(json.dumps(info))
    return info


def find_input(name):
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    return Path(hits[0]) if hits else None


def split_digest():
    return hashlib.sha256((REPO / "configs/split.yaml").read_bytes()).hexdigest()


def build_manifest(archive):
    """Rebuild index + manifest from the local zip; fail if the split differs from the repo."""
    before = split_digest()
    py("data/build_index", "--archive", archive)
    py("data/make_split")
    if split_digest() != before:
        raise SystemExit("split.yaml changed: the split is not reproducible, stopping")
    log("split reproduced exactly (configs/split.yaml unchanged)")


def attach_data():
    """Training/eval stages: the zip saved by the data kernel; the manifest is rebuilt from it
    with the current code (cleaning rule included) and checked against the frozen split."""
    archive = find_input("TSfabrics.zip")
    if archive is None:
        raise SystemExit("TSfabrics.zip not attached: add the vi-data kernel output as input")
    (REPO / "data").mkdir(exist_ok=True)
    build_manifest(archive)
    return archive


def calibrate(model):
    d = REPO / "runs" / model / f"seed{SEED}"
    if (d / "val_scores.parquet").exists():
        py("training/calibrate_thresholds", "--model", model, "--run", d, check=False)


def train(model, archive, *extra, check=True):
    rc = py(
        "training/train",
        "--model",
        model,
        "--data",
        archive,
        "--seed",
        SEED,
        "--resume",
        *extra,
        check=check,
    )
    calibrate("efficient_ad" if model == "efficientad" else model)
    return rc


# ---------------------------------------------------------------- stages


def stage_data():
    pip_install("ultralytics>=8.3", "anomalib>=2.0")
    environment()
    archive = WORK / "TSfabrics.zip"
    py("data/download_dataset", "--dest", WORK)
    build_manifest(archive)
    py("data/audit_masks", "--archive", archive)
    run(sys.executable, "kaggle/pixel_qa.py", archive)
    dry_run(archive)


def dry_run(archive, models=("resnet18", "unet", "yolov8n", "padim", "patchcore", "efficientad")):
    """Every model on a few hundred real frames, CPU, outputs kept apart from real runs."""
    import pandas as pd
    import yaml

    m = pd.read_parquet(REPO / "data/manifest.parquet")
    m = m[m["split"] != "test"]
    parts = []
    for split, n_pos, n_neg in (("train", 40, 160), ("val", 20, 60)):
        g = m[m["split"] == split]
        parts += [
            g[g.binary_label == 1].sample(n_pos, random_state=0),
            g[g.binary_label == 0].sample(n_neg, random_state=0),
        ]
    dry = pd.concat(parts)
    dry.to_parquet(REPO / "data/manifest_dry.parquet", index=False)
    cfgdir = SCRATCH / "dry_cfg"
    cfgdir.mkdir(parents=True, exist_ok=True)
    results = {}
    for model in models:
        cfg = yaml.safe_load((REPO / f"configs/models/{model}.yaml").read_text())
        cfg.update(epochs=1, max_steps=30, num_workers=2, quantile_frames=50)
        cfg.pop("max_val_frames", None)
        if "max_train_frames" in cfg:
            cfg["max_train_frames"] = None if model in ("resnet18", "unet") else 100
        if model == "patchcore":
            cfg["max_train_frames"] = 10  # greedy coreset on CPU is slow; plumbing only
        if is_yolo(model):
            cfg["imgsz"] = 320
        p = cfgdir / f"{model}.yaml"
        p.write_text(yaml.safe_dump(cfg))
        t = time.time()
        rc = py(
            "training/train",
            "--model",
            model,
            "--config",
            p,
            "--data",
            archive,
            "--manifest",
            "data/manifest_dry.parquet",
            "--out",
            SCRATCH / "dry_runs",
            check=False,
        )
        results[model] = {"exit": rc, "seconds": round(time.time() - t)}
    out = REPO / "reports/kaggle"
    out.mkdir(parents=True, exist_ok=True)
    (out / "dry_run.json").write_text(
        json.dumps({"note": "plumbing check on ~280 frames; NOT results", **results}, indent=2)
    )
    log(json.dumps(results))


def stage_padim():
    environment()
    archive = attach_data()
    train("padim", archive)


def stage_gpu_sup():
    pip_install("ultralytics>=8.3")
    if not environment()["cuda"]:
        raise SystemExit("no GPU: refusing to run GPU stage on CPU")
    archive = attach_data()
    for model in ("resnet18", "unet", "yolov8n"):
        train(model, archive, check=False)


def stage_gpu_yolo26():
    """GPU. Train the YOLO26 sizes in VI_MODELS with the YOLOv8n recipe, then the same
    validation + test (clean and moderate corruptions) evaluation as the six models."""
    pip_install("ultralytics>=8.4")
    if not environment()["cuda"]:
        raise SystemExit("no GPU: refusing to run GPU stage on CPU")
    archive = attach_data()
    for model in os.environ["VI_MODELS"].split(","):
        log(f"{model}: training")
        train(model, archive, check=False)
    stage_final_jobs()


def stage_dry_yolo26():
    """CPU. Plumbing check before the GPU runs: short training of every YOLO26 size on ~280
    real frames, then the evaluation chain (VI_DRY=1) on a few validation frames."""
    pip_install("ultralytics>=8.4")
    environment()
    archive = attach_data()
    models = os.environ["VI_MODELS"].split(",")
    dry_run(archive, models=tuple(models))
    for m in models:
        src = SCRATCH / "dry_runs" / m / f"seed{SEED}"
        dst = REPO / "runs" / m / f"seed{SEED}"
        if src.exists() and not dst.exists():
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("yolo_data"))
        log(f"{m}: dry run dir {src} exists={src.exists()} weights={has_weights(m, dst)}")
    os.environ.update(VI_DRY="1", VI_DEVICE="cpu")
    stage_final_jobs()


START = time.time()


def budget_left():
    """Seconds left before this session should stop work and save (VI_BUDGET_H, default 11.3h
    of Kaggle's 12h cap, leaving time to write outputs)."""
    return float(os.environ.get("VI_BUDGET_H", "11.3")) * 3600 - (time.time() - START)


def run_until(cmd, seconds):
    """Run cmd; kill its whole process group when the time budget runs out. True if done."""
    log(f"$ {' '.join(map(str, cmd))} (budget {seconds / 3600:.2f} h)")
    p = subprocess.Popen(list(map(str, cmd)), cwd=REPO, start_new_session=True)
    try:
        rc = p.wait(timeout=max(seconds, 1))
        log(f"exit {rc}")
        return rc == 0
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, 9)
        p.wait()
        log("time budget reached: stopped; progress is saved and resumes in the next session")
        return False


def stage_cpu_yolo26():
    """CPU, one YOLO26 size (VI_MODELS), same recipe as YOLOv8n. Resumable across sessions:
    a follow-up kernel attaches this one's output and continues training from last.pt (saved
    every epoch with its optimizer and LR schedule), then runs the full val + test evaluation
    (stage final_jobs, CPU). Work stops before Kaggle's 12-hour cap so outputs are saved."""
    pip_install("ultralytics>=8.4")
    environment()
    archive = attach_data()
    (m,) = os.environ["VI_MODELS"].split(",")
    copy_runs("/kaggle/input/**/vi/runs/*/seed*", [m], keep_last=True)
    d = REPO / "runs" / m / f"seed{SEED}"
    done = (d / "summary.json").exists()
    res = d / "train/results.csv"
    epochs = max(len(res.read_text().splitlines()) - 1, 0) if res.exists() else 0
    log(f"{m}: summary={done}, epochs so far={epochs}")
    if not done:
        ok = run_until(
            [sys.executable, "scripts/training/train.py", "--model", m, "--data", archive,
             "--seed", SEED, "--resume"],
            budget_left(),
        )  # fmt: skip
        if res.exists():
            print_files([res])
        if not ok:
            return
        calibrate(m)
    os.environ["VI_DEVICE"] = "cpu"
    if budget_left() < 1800:
        log("training done; evaluation runs in the next session")
        return
    run_until([sys.executable, "kaggle/runner.py", "final_jobs"], budget_left())
    print_files(sorted((REPO / "runs").glob(f"{m}/seed*/*metrics*.json")))


def stage_gpu_anom():
    pip_install("anomalib>=2.0")
    if not environment()["cuda"]:
        raise SystemExit("no GPU: refusing to run GPU stage on CPU")
    archive = attach_data()
    for model in os.environ.get("VI_MODELS", "patchcore,efficientad").split(","):
        train(model, archive, check=False)


def per_sequence_report():
    """Diagnostic: frame AUROC within each validation sequence that has defects, and the mean
    score of normal frames per sequence (exposes condition shifts between sequences)."""
    import pandas as pd

    sys.path.insert(0, str(REPO / "src"))
    from visioninspect.metrics.ranking import auroc

    man = pd.read_parquet(REPO / "data/manifest.parquet")[
        ["image_path", "sequence_id", "binary_label", "cutline_mask_path"]
    ]
    rows = []
    for f in sorted((REPO / "runs").glob("*/seed*/val_scores.parquet")):
        s = pd.read_parquet(f).drop(columns="label").merge(man, on="image_path")
        for seq, g in s.groupby("sequence_id"):
            n = g[g.binary_label == 0]
            rows.append(
                {
                    "model": f.parent.parent.name,
                    "sequence": seq,
                    "frames": len(g),
                    "defects": int(g.binary_label.sum()),
                    "auroc": auroc(g.binary_label, g.image_score)
                    if 0 < g.binary_label.sum() < len(g)
                    else None,
                    "normal_mean": float(n.image_score.mean()),
                    "normal_cutline_mean": float(n[n.cutline_mask_path.notna()].image_score.mean()),
                    "defect_mean": float(g[g.binary_label == 1].image_score.mean()),
                }
            )
    out = REPO / "reports/metrics/per_sequence.csv"
    pd.DataFrame(rows).to_csv(out, index=False)


def stage_dry_effad():
    """CPU. Real-data dry run of EfficientAD only (before spending GPU on a rerun)."""
    pip_install("anomalib>=2.0")
    environment()
    archive = attach_data()
    dry_run(archive, models=("efficientad",))


def stage_eval():
    """CPU. Gather runs from the attached training kernels, evaluate on validation, and print
    every report so it can be read from the kernel log."""
    environment()
    archive = attach_data()
    for d in sorted(glob.glob("/kaggle/input/**/vi/runs/*/seed*", recursive=True)):
        dest = REPO / "runs" / Path(d).parent.name / Path(d).name
        usable = (Path(d) / "summary.json").exists() or (Path(d) / "train/weights/best.pt").exists()
        if usable and not dest.exists():
            shutil.copytree(
                d, dest, ignore=shutil.ignore_patterns("last.pt", "*.ckpt", "yolo_data")
            )
            log(f"run {d}")
    for d in sorted((REPO / "runs").glob("yolov8n/seed*")):
        if (d / "train/weights/best.pt").exists() and not (d / "val_scores.parquet").exists():
            py("training/finish_yolo_run", "--run", d, "--data", archive, check=False)
    # Runs trained before the cleaning rule: re-score pixel metrics with cleaned masks.
    for d in sorted((REPO / "runs").glob("unet/seed*")):
        summ = json.loads((d / "summary.json").read_text())
        if (d / "best.pt").exists() and not summ.get("cleaned_annotations"):
            py("training/rescore_validation", "--run", d, "--data", archive, check=False)
    thr = REPO / "configs/thresholds.yaml"
    for t in sorted(glob.glob("/kaggle/input/**/vi/configs/thresholds.yaml", recursive=True)):
        log(f"thresholds from {t}")
    for d in sorted((REPO / "runs").glob("*/seed*")):
        calibrate(d.parent.name)
    py("evaluation/build_leaderboard", "--seed", SEED, check=False)
    try:
        per_sequence_report()
    except Exception as e:  # diagnostic only; never block the report printout
        log(f"per-sequence report failed: {e!r}")
    files = sorted((REPO / "reports/metrics").glob("*")) + [thr]
    files += sorted((REPO / "runs").glob("*/seed*/summary.json"))
    files += sorted((REPO / "runs").glob("*/seed*/train/results.csv"))
    for f in files:
        if f.exists() and f.stat().st_size < 2_000_000:
            name = f.relative_to(REPO) if f.is_relative_to(REPO) else f  # dry runs: scratch
            print(f"=====BEGIN {name}=====")
            print(f.read_text())
            print(f"=====END {name}=====", flush=True)


POST_MODELS = ("unet", "padim", "resnet18", "patchcore", "yolov8n", "efficient_ad")
CKPT = {"resnet18": "best.pt", "unet": "best.pt", "padim": "model.pt", "patchcore": "model.pt"}
ONNX_MODELS = set(CKPT)  # export.py covers the shared-contract torch models


def is_yolo(model):
    return model.startswith("yolo")


def has_weights(model, run):
    if is_yolo(model):
        return (run / "train/weights/best.pt").exists()
    if model == "efficient_ad":
        return any((run / "anomalib").rglob("*.ckpt")) if (run / "anomalib").exists() else False
    return (run / CKPT[model]).exists()


def print_files(files):
    for f in files:
        f = Path(f)
        if f.exists() and f.stat().st_size < 2_000_000:
            name = f.relative_to(REPO) if f.is_relative_to(REPO) else f  # dry runs: scratch
            print(f"=====BEGIN {name}=====")
            print(f.read_text())
            print(f"=====END {name}=====", flush=True)


def copy_runs(pattern, models=None, keep_last=False):
    """Copy runs from attached kernels. A run is taken from the first source that holds its
    weights (vi-eval drops Anomalib .ckpt files, so EfficientAD comes from vi-gpu-effad)."""
    for d in sorted(glob.glob(pattern, recursive=True)):
        m = Path(d).parent.name
        if models and m not in models:
            continue
        dest = REPO / "runs" / m / Path(d).name
        if dest.exists() and (m not in POST_MODELS or has_weights(m, dest)):
            continue
        if dest.exists() and not has_weights(m, Path(d)):
            continue
        shutil.copytree(
            d,
            dest,
            ignore=shutil.ignore_patterns(
                *(() if keep_last else ("last.pt",)), "yolo_data", "*.mp4", "last*.ckpt"
            ),
            dirs_exist_ok=True,
        )
        log(f"run {d}")


def merge_threshold_files(paths):
    import yaml

    dest = REPO / "configs/thresholds.yaml"
    doc = (yaml.safe_load(dest.read_text()) if dest.exists() else {}) or {}
    doc.setdefault("models", {})
    doc["models"] = doc["models"] or {}
    for p in paths:
        src = (yaml.safe_load(Path(p).read_text()) or {}).get("models") or {}
        for m, v in src.items():
            doc["models"][m] = {**(doc["models"].get(m) or {}), **(v or {})}
        log(f"thresholds merged from {p}")
    dest.write_text(yaml.safe_dump(doc, sort_keys=False))


def stage_post():
    """CPU. For each model in VI_MODELS: freeze a pixel threshold on validation, replay every
    validation sequence through the event tracker, rerun under corruptions (VI_CORRUPTIONS,
    default moderate), benchmark the PyTorch CPU path, export ONNX with parity and benchmark
    it. Sources: vi-data (zip) and vi-eval (runs with checkpoints + frozen image thresholds)."""
    models = [m for m in os.environ.get("VI_MODELS", ",".join(POST_MODELS)).split(",") if m]
    extras = ["onnx>=1.16", "onnxruntime>=1.18"]
    extras += ["ultralytics>=8.3"] if any(map(is_yolo, models)) else []
    extras += ["anomalib>=2.0"] if "efficient_ad" in models else []
    pip_install(*extras)
    environment()
    archive = attach_data()
    copy_runs("/kaggle/input/**/vi/runs/*/seed*", models)
    merge_threshold_files(
        sorted(glob.glob("/kaggle/input/**/vi/configs/thresholds.yaml", recursive=True))
    )
    corr = os.environ.get("VI_CORRUPTIONS", "moderate")
    extra = ["--max-sequences", os.environ["VI_MAX_SEQ"]] if os.environ.get("VI_MAX_SEQ") else []
    files = []
    for m in models:
        d = REPO / "runs" / m / f"seed{SEED}"
        if not has_weights(m, d):
            log(f"{m}: no weights in {d}, skipping")
            continue
        py(
            "evaluation/evaluate_streams",
            "--model",
            m,
            "--run",
            d,
            "--data",
            archive,
            "--calibrate-pixel",
            "--corruptions",
            corr,
            *extra,
            check=False,
        )
        bench = ["--data", archive, "--manifest", "data/manifest.parquet"]
        bench += ["--warmup", 20, "--frames", 300]
        py(
            "evaluation/benchmark_latency",
            "--model",
            m,
            "--run",
            d,
            *bench,
            "--out",
            d / "benchmark.json",
            check=False,
        )
        files += [d / f for f in ("event_metrics.json", "robustness.csv", "benchmark.json")]
        if m not in ONNX_MODELS:
            continue
        ck, onnx_dir = d / CKPT[m], REPO / "artifacts/onnx"
        py(
            "deployment/export_onnx",
            "--model",
            m,
            "--checkpoint",
            ck,
            "--data",
            archive,
            "--manifest",
            "data/manifest.parquet",
            "--out",
            onnx_dir,
            check=False,
        )
        onnx = onnx_dir / f"{m}.onnx"
        if onnx.exists():
            py(
                "evaluation/benchmark_latency",
                "--model",
                m,
                "--run",
                d,
                "--onnx",
                onnx,
                *bench,
                "--out",
                d / "benchmark_onnx.json",
                check=False,
            )
        files += [d / "benchmark_onnx.json", onnx_dir / f"{m}_export.json"]
    print_files(files + [REPO / "configs/thresholds.yaml"])


def stage_final():
    """CPU. Merge the vi-post-* outputs into the vi-eval runs, re-rank with event and speed
    metrics, and render a demo video of the top candidate on one validation sequence."""
    environment()
    archive = attach_data()
    copy_runs("/kaggle/input/**/vi/runs/*/seed*")
    for f in ("event_metrics.json", "robustness.csv", "benchmark.json", "benchmark_onnx.json"):
        for src in sorted(glob.glob(f"/kaggle/input/**/vi/runs/*/seed*/{f}", recursive=True)):
            dest = REPO / "runs" / Path(src).parent.parent.name / Path(src).parent.name / f
            if dest.parent.exists():
                shutil.copy(src, dest)
    merge_threshold_files(
        sorted(glob.glob("/kaggle/input/**/vi/configs/thresholds.yaml", recursive=True))
    )
    py("evaluation/build_leaderboard", "--seed", SEED, check=False)
    import pandas as pd

    cand = REPO / "reports/metrics/candidates.csv"
    board = pd.read_csv(REPO / "reports/metrics/leaderboard.csv")
    pick = pd.read_csv(cand)["model"].tolist() if cand.exists() else []
    pick = [m for m in pick if m in POST_MODELS] or [
        m for m in board.sort_values("frame_auprc", ascending=False)["model"] if m in POST_MODELS
    ]
    if pick:
        m = pick[0]
        man = pd.read_parquet(REPO / "data/manifest.parquet")
        val = man[man["split"] == "val"]
        seq = val.groupby("sequence_id")["binary_label"].sum().idxmax()
        out = REPO / "reports/video" / f"{m}_{seq}.mp4"
        py(
            "deployment/replay_video",
            "--model",
            m,
            "--run",
            REPO / "runs" / m / f"seed{SEED}",
            "--data",
            archive,
            "--manifest",
            "data/manifest.parquet",
            "--sequence",
            seq,
            "--out",
            out,
            check=False,
        )
        print_files([out.with_suffix(".summary.json")])
    print_files(
        sorted((REPO / "reports/metrics").glob("*"))
        + [REPO / "configs/thresholds.yaml"]
        + sorted((REPO / "runs").glob("*/seed*/robustness.csv"))
    )


def py_env(env, script, *args):
    """Like py(), with extra environment variables (e.g. CUDA_VISIBLE_DEVICES), never fatal."""
    log(f"$ [{env}] {script} " + " ".join(map(str, args)))
    t = time.time()
    r = subprocess.run(
        [sys.executable, f"scripts/{script}.py", *map(str, args)],
        cwd=REPO,
        env={**os.environ, **env},
    )
    log(f"{script} {args[:2]} exit {r.returncode} after {time.time() - t:.0f}s")
    return r.returncode


def on_gpus(jobs_per_gpu):
    """Run each GPU's job list sequentially, the GPUs in parallel (Kaggle T4 x2)."""
    import threading

    def worker(gpu, jobs):
        for script, args, extra in jobs:
            py_env({"CUDA_VISIBLE_DEVICES": str(gpu), **extra}, script, *args)

    threads = [
        threading.Thread(target=worker, args=(g, jobs)) for g, jobs in enumerate(jobs_per_gpu)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def stage_gpu_eval():
    """GPU (T4 x2). Everything after training in one session, two GPUs in parallel:
    finish YOLO scoring and re-score U-Net, calibrate, evaluate; stream/event and robustness
    evaluation of all six models; CPU benchmarks and ONNX export (CPU numbers, labelled so);
    final ranking with event metrics and the demo video. Same computations as the CPU stages,
    so accuracy is unchanged; only the device differs."""
    pip_install("ultralytics>=8.3", "anomalib>=2.0", "onnx>=1.16", "onnxruntime>=1.18")
    if not environment()["cuda"]:
        raise SystemExit("no GPU: refusing to run GPU stage on CPU")
    archive = attach_data()
    copy_runs("/kaggle/input/**/vi/runs/*/seed*")
    run_dir = {m: REPO / "runs" / m / f"seed{SEED}" for m in POST_MODELS}
    for m, d in run_dir.items():
        log(f"{m}: weights={has_weights(m, d)} at {d}")

    # A. Leftovers from training, one per GPU.
    a = [[], []]
    d = run_dir["yolov8n"]
    if has_weights("yolov8n", d) and not (d / "val_scores.parquet").exists():
        a[0].append(("training/finish_yolo_run", ["--run", d, "--data", archive], {}))
    d = run_dir["unet"]
    if has_weights("unet", d):
        summ = json.loads((d / "summary.json").read_text())
        if not summ.get("cleaned_annotations") and not summ.get(
            "rescored_with_cleaned_annotations"
        ):
            a[1].append(("training/rescore_validation", ["--run", d, "--data", archive], {}))
    on_gpus(a)
    for m, d in run_dir.items():
        if (d / "val_scores.parquet").exists():
            calibrate(m)
    py("evaluation/build_leaderboard", "--seed", SEED, check=False)
    try:
        per_sequence_report()
    except Exception as e:  # diagnostic only
        log(f"per-sequence report failed: {e!r}")
    print_files(
        sorted((REPO / "reports/metrics").glob("*"))
        + [REPO / "configs/thresholds.yaml"]
        + sorted((REPO / "runs").glob("*/seed*/summary.json"))
    )

    # B. Stream/event + robustness evaluation on GPU. Each GPU writes its own thresholds file
    # (pixel thresholds), merged afterwards, so the two workers never race on one file.
    corr = os.environ.get("VI_CORRUPTIONS", "moderate")
    split = [["unet", "patchcore", "yolov8n"], ["efficient_ad", "padim", "resnet18"]]
    b = [[], []]
    for g, models in enumerate(split):
        thr = REPO / f"configs/thresholds_gpu{g}.yaml"
        shutil.copy(REPO / "configs/thresholds.yaml", thr)
        for m in models:
            if has_weights(m, run_dir[m]):
                args = ["--model", m, "--run", run_dir[m], "--data", archive, "--device", "cuda"]
                args += ["--calibrate-pixel", "--corruptions", corr, "--thresholds", thr]
                b[g].append(("evaluation/evaluate_streams", args, {}))
    on_gpus(b)
    merge_threshold_files([REPO / f"configs/thresholds_gpu{g}.yaml" for g in range(2)])

    # C. CPU benchmarks (target-hardware proxy, labelled as Kaggle CPU) and ONNX export.
    bench = ["--data", archive, "--manifest", "data/manifest.parquet", "--warmup", 20]
    bench += ["--frames", 300]
    files = []
    for m, d in run_dir.items():
        if not has_weights(m, d):
            continue
        py(
            "evaluation/benchmark_latency",
            "--model",
            m,
            "--run",
            d,
            *bench,
            "--out",
            d / "benchmark.json",
            check=False,
        )
        files += [d / f for f in ("event_metrics.json", "robustness.csv", "benchmark.json")]
        if m in ONNX_MODELS:
            onnx_dir = REPO / "artifacts/onnx"
            py(
                "deployment/export_onnx",
                "--model",
                m,
                "--checkpoint",
                d / CKPT[m],
                "--data",
                archive,
                "--manifest",
                "data/manifest.parquet",
                "--out",
                onnx_dir,
                check=False,
            )
            onnx = onnx_dir / f"{m}.onnx"
            if onnx.exists():
                py(
                    "evaluation/benchmark_latency",
                    "--model",
                    m,
                    "--run",
                    d,
                    "--onnx",
                    onnx,
                    *bench,
                    "--out",
                    d / "benchmark_onnx.json",
                    check=False,
                )
            files += [d / "benchmark_onnx.json", onnx_dir / f"{m}_export.json"]
    print_files(files)

    # D. Final ranking with event and speed metrics, demo video of the top candidate.
    py("evaluation/build_leaderboard", "--seed", SEED, check=False)
    import pandas as pd

    cand = REPO / "reports/metrics/candidates.csv"
    board = pd.read_csv(REPO / "reports/metrics/leaderboard.csv")
    pick = pd.read_csv(cand)["model"].tolist() if cand.exists() else []
    pick = [m for m in pick if m in POST_MODELS] or [
        m for m in board.sort_values("frame_auprc", ascending=False)["model"] if m in POST_MODELS
    ]
    if pick:
        m = pick[0]
        man = pd.read_parquet(REPO / "data/manifest.parquet")
        val = man[man["split"] == "val"]
        seq = val.groupby("sequence_id")["binary_label"].sum().idxmax()
        out = REPO / "reports/video" / f"{m}_{seq}.mp4"
        py(
            "deployment/replay_video",
            "--model",
            m,
            "--run",
            run_dir[m],
            "--data",
            archive,
            "--manifest",
            "data/manifest.parquet",
            "--sequence",
            seq,
            "--out",
            out,
            check=False,
        )
        print_files([out.with_suffix(".summary.json")])
    print_files(
        sorted((REPO / "reports/metrics").glob("*"))
        + [REPO / "configs/thresholds.yaml"]
        + sorted((REPO / "runs").glob("*/seed*/robustness.csv"))
        + sorted((REPO / "runs").glob("*/seed*/summary.json"))
    )


def _frozen_setup():
    """Runs and frozen validation thresholds from the attached vi-gpu-eval output."""
    archive = attach_data()
    copy_runs("/kaggle/input/**/vi/runs/*/seed*")
    src = sorted(glob.glob("/kaggle/input/**/vi/configs/thresholds.yaml", recursive=True))
    if not src:
        raise SystemExit("no frozen thresholds.yaml from vi-gpu-eval attached")
    shutil.copy(src[0], REPO / "configs/thresholds.yaml")
    log(f"frozen thresholds from {src[0]}")
    import yaml

    thr = (yaml.safe_load((REPO / "configs/thresholds.yaml").read_text()) or {}).get("models") or {}
    run_dir = {m: REPO / "runs" / m / f"seed{SEED}" for m in POST_MODELS}
    ready = []
    for m, d in run_dir.items():
        t = thr.get(m) or {}
        ok = has_weights(m, d) and t.get("image") is not None
        ok = ok and (m == "resnet18" or is_yolo(m) or t.get("pixel") is not None)
        log(
            f"{m}: weights={has_weights(m, d)} "
            f"image_thr={t.get('image')} pixel_thr={t.get('pixel')}"
        )
        if ok:
            ready.append(m)
    return archive, run_dir, ready


TEST_SPLIT = [["unet", "patchcore", "yolov8n"], ["efficient_ad", "padim", "resnet18"]]


def stage_dry_test():
    """CPU. Plumbing check for gpu_test on a few validation frames per model (never test)."""
    pip_install("ultralytics>=8.3", "anomalib>=2.0")
    environment()
    archive, run_dir, ready = _frozen_setup()
    for m in ready:
        args = ["--model", m, "--run", run_dir[m], "--data", archive, "--split", "val"]
        args += ["--max-sequences", 1, "--max-frames", 30, "--corruptions", "contrast:moderate"]
        py("evaluation/evaluate_streams", *args, check=False)
    log(f"ready for test: {ready}")


def stage_gpu_test():
    """GPU (T4 x2). Final report on the sealed test split: all six models, clean plus the
    moderate corruptions, with every threshold frozen from validation (no calibration here)."""
    pip_install("ultralytics>=8.3", "anomalib>=2.0")
    if not environment()["cuda"]:
        raise SystemExit("no GPU: refusing to run GPU stage on CPU")
    archive, run_dir, ready = _frozen_setup()
    corr = os.environ.get("VI_CORRUPTIONS", "moderate")
    jobs = [[], []]
    for g, models in enumerate(TEST_SPLIT):
        for m in models:
            if m in ready:
                args = ["--model", m, "--run", run_dir[m], "--data", archive, "--device", "cuda"]
                args += ["--split", "test", "--corruptions", corr]
                jobs[g].append(("evaluation/evaluate_streams", args, {}))
    on_gpus(jobs)
    import pandas as pd

    rows = []
    for d in run_dir.values():
        f = d / "test_metrics.json"
        if f.exists():
            r = json.loads(f.read_text())
            for k in ("frame_auroc_ci95", "frame_auprc_ci95"):
                r[k] = json.dumps(r.get(k))
            rows.append(r)
    out = REPO / "reports/metrics"
    out.mkdir(parents=True, exist_ok=True)
    if rows:
        pd.DataFrame(rows).to_csv(out / "test_leaderboard.csv", index=False)
    print_files(
        [out / "test_leaderboard.csv", REPO / "configs/thresholds.yaml"]
        + sorted((REPO / "runs").glob("*/seed*/test_metrics.json"))
        + sorted((REPO / "runs").glob("*/seed*/test_robustness.csv"))
        + sorted((REPO / "runs").glob("*/seed*/test_event_metrics.json"))
    )


CONDITIONS = ["clean"] + [
    f"{n}:moderate"
    for n in ("brightness_dark", "brightness_bright", "motion_blur", "gaussian_noise", "contrast")
]


def stage_final_jobs():
    """Validation clean pass + test (clean and moderate corruptions) for the models in
    VI_MODELS, as many small jobs as there are CPU cores, spread over the GPUs.

    Per model, in order: leftover training scoring (YOLO val scores, U-Net re-score with
    cleaned masks) -> image threshold (calibrate.py, 95% recall on val) -> one validation job
    (pixel threshold and AUPRO range frozen, val event metrics) -> one test job per condition,
    in parallel -> assemble. Each job runs the unchanged per-frame Predictor path; only the
    scheduling is parallel. VI_DRY=1: CPU plumbing check on a few validation frames only."""
    import threading

    pip_install("ultralytics>=8.3", "anomalib>=2.0")
    dry = os.environ.get("VI_DRY") == "1"
    env = environment()
    gpus = len(env["gpus"]) if env["cuda"] else 0
    on_cpu = os.environ.get("VI_DEVICE") == "cpu"
    if on_cpu:
        gpus = 0
    elif not dry and not env["cuda"]:
        raise SystemExit("no GPU: refusing to run GPU stage on CPU")
    models = [m for m in os.environ.get("VI_MODELS", ",".join(POST_MODELS)).split(",") if m]
    archive = attach_data()
    # EfficientAD from its rerun (vi-gpu-anom's first attempt hit OOM), then everything else.
    copy_runs("/kaggle/input/**/vi-gpu-effad/**/vi/runs/*/seed*", models)
    copy_runs("/kaggle/input/**/vi/runs/*/seed*", models)
    for m in models:
        log(
            f"{m}: run sources "
            + ", ".join(sorted(glob.glob(f"/kaggle/input/**/vi/runs/{m}/seed*", recursive=True)))
        )
    slots = max(2, os.cpu_count() or 4)
    tokens = __import__("queue").Queue()
    for i in range(slots):
        tokens.put(i % gpus if gpus else None)
    device = "cpu" if dry or not gpus else "cuda"
    log(f"models {models}, {slots} job slots over {gpus} GPUs, device {device}, dry={dry}")

    def job(script, *args):
        g = tokens.get()
        try:
            extra = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1"}
            if g is not None:
                extra["CUDA_VISIBLE_DEVICES"] = str(g)
            return py_env(extra, script, *args)
        finally:
            tokens.put(g)

    debug = ["--max-sequences", 1, "--max-frames", 20] if dry else []

    def chain(m):
        log(f"{m}: start")
        d = REPO / "runs" / m / f"seed{SEED}"
        if not has_weights(m, d):
            log(f"{m}: no weights at {d}, skipped")
            return
        thr = REPO / f"configs/thresholds_{m}.yaml"
        if not dry and is_yolo(m) and not (d / "val_scores.parquet").exists():
            job("training/finish_yolo_run", "--run", d, "--data", archive)
        if not dry and m == "unet":
            summ = json.loads((d / "summary.json").read_text())
            if not summ.get("cleaned_annotations") and not summ.get(
                "rescored_with_cleaned_annotations"
            ):
                job("training/rescore_validation", "--run", d, "--data", archive)
        if (d / "val_scores.parquet").exists():
            py(
                "training/calibrate_thresholds",
                "--model",
                m,
                "--run",
                d,
                "--thresholds",
                thr,
                check=False,
            )
        if dry and not thr.exists():
            thr.write_text(f"models:\n  {m}:\n    image: 0.5\n")  # dry run only
        common = ["--model", m, "--run", d, "--data", archive, "--device", device]
        common += ["--thresholds", thr, "--corruptions", "moderate", "--io-workers", 2]
        pix = [] if m == "resnet18" or is_yolo(m) else ["--calibrate-pixel"]
        if job(
            "evaluation/evaluate_streams",
            *common,
            "--split",
            "val",
            "--only",
            "clean",
            *pix,
            *debug,
        ):
            log(f"{m}: validation job failed, no test jobs")
            return
        split = ["--split", "val"] if dry else ["--split", "test"]
        ts = [
            threading.Thread(
                target=job,
                args=("evaluation/evaluate_streams", *common, *split, "--only", c, *debug),
            )
            for c in CONDITIONS
        ]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        py("evaluation/evaluate_streams", *common, *split, "--assemble", check=False)
        log(f"{m}: all jobs done")

    chains = [threading.Thread(target=chain, args=(m,)) for m in models]
    for t in chains:
        t.start()
    for t in chains:
        t.join()
    merge_threshold_files(sorted((REPO / "configs").glob("thresholds_*.yaml")))
    if not dry:
        py("evaluation/build_leaderboard", "--seed", SEED, check=False)
        rows = []
        for m in models:
            f = REPO / "runs" / m / f"seed{SEED}" / "test_metrics.json"
            if f.exists():
                r = json.loads(f.read_text())
                for k in ("frame_auroc_ci95", "frame_auprc_ci95", "aupro_score_range_from_val"):
                    r[k] = json.dumps(r.get(k))
                rows.append(r)
        if rows:
            import pandas as pd

            out = REPO / "reports/metrics"
            out.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(out / "test_leaderboard.csv", index=False)
    rd = [REPO / "runs" / m / f"seed{SEED}" for m in models]
    print_files(
        sorted((REPO / "reports/metrics").glob("*"))
        + [REPO / "configs/thresholds.yaml"]
        + [d / f for d in rd for f in ("summary.json", "event_metrics.json", "robustness.csv")]
        + [d / f for d in rd for f in ("test_metrics.json", "test_robustness.csv")]
        + [d / "test_event_metrics.json" for d in rd]
        + sorted(p for d in rd for p in (d / "conditions").glob("*.json"))
    )


PC_SESSIONS = int(os.environ.get("VI_PC_SESSIONS", "5"))
PC_PROCS = 4  # Kaggle CPU sessions have 4 cores


def _pc_thresholds():
    src = sorted(glob.glob("/kaggle/input/**/configs/thresholds_patchcore.yaml", recursive=True))
    if not src:
        raise SystemExit("attach vi-cpu-pc-calib: no frozen PatchCore thresholds")
    dest = REPO / "configs/thresholds_patchcore.yaml"
    shutil.copy(src[0], dest)
    log(f"frozen PatchCore thresholds from {src[0]}:\n{dest.read_text()}")
    return dest


def stage_pc_calib():
    """CPU. PatchCore image threshold (95% recall on val scores) and, on validation frames
    only, its pixel threshold and AUPRO range. Frozen for the test shards."""
    environment()
    archive = attach_data()
    copy_runs("/kaggle/input/**/vi/runs/*/seed*", ["patchcore"])
    d = REPO / "runs/patchcore" / f"seed{SEED}"
    thr = REPO / "configs/thresholds_patchcore.yaml"
    py("training/calibrate_thresholds", "--model", "patchcore", "--run", d, "--thresholds", thr)
    py(
        "evaluation/evaluate_streams",
        "--model",
        "patchcore",
        "--run",
        d,
        "--data",
        archive,
        "--split",
        "val",
        "--thresholds",
        thr,
        "--calibrate-pixel",
        "--calibrate-only",
    )
    print_files([thr])


def stage_pc_shards():
    """CPU. One of PC_SESSIONS sessions scoring PatchCore test frames: PC_PROCS processes,
    each a contiguous slice of frames, for every condition in VI_PC_CONDS."""
    environment()
    archive = attach_data()
    copy_runs("/kaggle/input/**/vi/runs/*/seed*", ["patchcore"])
    thr = _pc_thresholds()
    k = int(os.environ["VI_PC_SESSION"])
    n = PC_SESSIONS * PC_PROCS
    d = REPO / "runs/patchcore" / f"seed{SEED}"
    conds = os.environ.get("VI_PC_CONDS", "clean").split(",")
    jobs = [[] for _ in range(PC_PROCS)]
    for c in conds:
        for j in range(PC_PROCS):
            args = ["--model", "patchcore", "--run", d, "--data", archive, "--split", "test"]
            args += ["--thresholds", thr, "--only", c, "--frame-shard", f"{k * PC_PROCS + j}/{n}"]
            args += ["--io-workers", 1]
            jobs[j].append(("evaluation/evaluate_streams", args, {}))
    import threading

    def worker(js):
        for script, args, _ in js:
            py_env({"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}, script, *args)

    ts = [threading.Thread(target=worker, args=(js,)) for js in jobs]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    got = sorted((d / "conditions").glob("*.npz"))
    log(f"session {k}: {len(got)} shard files: {[f.name for f in got]}")
    # keep only this session's small outputs (the model bank is not needed downstream)
    for f in d.iterdir():
        if f.name != "conditions":
            shutil.rmtree(f) if f.is_dir() else f.unlink()


def stage_pc_merge():
    """CPU. Merge every PatchCore test shard: metrics, events, robustness, test_metrics."""
    environment()
    archive = attach_data()
    thr = _pc_thresholds()
    d = REPO / "runs/patchcore" / f"seed{SEED}"
    (d / "conditions").mkdir(parents=True, exist_ok=True)
    for f in glob.glob("/kaggle/input/**/runs/patchcore/seed*/conditions/*.npz", recursive=True):
        shutil.copy(f, d / "conditions" / Path(f).name)
    conds = os.environ.get("VI_PC_CONDS", "clean")
    n = PC_SESSIONS * PC_PROCS
    args = ["--model", "patchcore", "--run", d, "--data", archive, "--split", "test"]
    args += ["--thresholds", thr, "--only", conds, "--merge-frame-shards", n]
    py("evaluation/evaluate_streams", *args)
    if "," in conds:
        py("evaluation/evaluate_streams", *args[:8], "--assemble", check=False)
    print_files(
        [d / "test_metrics.json", d / "test_event_metrics.json", d / "test_robustness.csv"]
        + sorted((d / "conditions").glob("*.json"))
    )


SWEEP_SHARDS = {"yolov8n": 2, "unet": 3}


def stage_thr_score():
    """CPU. One shard of the validation scoring for the threshold sweep (VI_MODEL, VI_SHARD)."""
    pip_install("ultralytics>=8.3")
    environment()
    archive = attach_data()
    m = os.environ["VI_MODEL"]
    copy_runs("/kaggle/input/**/vi/runs/*/seed*", [m])
    d = REPO / "runs" / m / f"seed{SEED}"
    out = REPO / "reports/thresholds"
    py_env(
        {"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"},
        "evaluation/sweep_alarm_thresholds",
        "--phase",
        "score",
        "--model",
        m,
        "--run",
        d,
        "--data",
        archive,
        "--out",
        out,
        "--shard",
        os.environ["VI_SHARD"],
    )
    log(f"files: {sorted(p.name for p in out.glob('*'))}")


def stage_thr_sweep():
    """CPU. Merge the scoring shards and sweep thresholds on validation."""
    environment()
    archive = attach_data()
    out = REPO / "reports/thresholds"
    out.mkdir(parents=True, exist_ok=True)
    spec = {}
    for m, n in SWEEP_SHARDS.items():
        files = []
        for i in range(n):
            hits = glob.glob(f"/kaggle/input/**/sweep_{m}_{i}of{n}.json", recursive=True)
            if not hits:
                raise SystemExit(f"missing scoring shard {m} {i}/{n}")
            files.append(hits[0])
        spec[m] = ",".join(files)
    py(
        "evaluation/sweep_alarm_thresholds",
        "--phase",
        "sweep",
        "--data",
        archive,
        "--yolo",
        spec["yolov8n"],
        "--unet",
        spec["unet"],
        "--out",
        out,
        "--tracker-grid",
    )
    print_files([out / "tracker_picks.csv", out / "tracker_sweep.csv"])


def stage_padim_assist():
    """CPU. Would the saved old-split PaDiM catch val events that the deployed YOLOv8n misses?
    Saved per-frame outputs only: YOLO boxes from the threshold-sweep shards, PaDiM scores
    from vi-cpu-padim. Validation only."""
    environment()
    archive = attach_data()
    n = SWEEP_SHARDS["yolov8n"]
    shards = []
    for i in range(n):
        hits = glob.glob(f"/kaggle/input/**/sweep_yolov8n_{i}of{n}.json", recursive=True)
        if not hits:
            raise SystemExit(f"missing YOLO scoring shard {i}/{n}")
        shards.append(hits[0])
    pad = glob.glob("/kaggle/input/**/padim/seed42/val_scores.parquet", recursive=True)
    if not pad:
        print("\n".join(glob.glob("/kaggle/input/*/*")))
        raise SystemExit("PaDiM val_scores.parquet not found in the attached outputs")
    log(f"YOLO shards {shards}; PaDiM scores {pad[0]}")
    out = REPO / "reports/padim_assist"
    py(
        "evaluation/padim_assist",
        "--data",
        archive,
        "--yolo",
        ",".join(shards),
        "--padim",
        pad[0],
        "--out",
        out,
    )
    if not (out / "padim_assist.csv").exists():
        raise SystemExit("padim_assist produced no results")
    print_files([out / "padim_assist.csv", out / "padim_assist.json"])


def pilot_manifest(src, dest, n_holes=400, n_normal=643, seed=SEED):
    """Pilot train sample: every non-hole defect frame, a seeded share of hole frames and of
    normal frames (cutline frames included at their natural rate). Val and test unchanged."""
    import pandas as pd

    m = pd.read_parquet(src)
    tr = m[m["split"] == "train"]
    pos = tr[tr["binary_label"] == 1]
    keep = [
        pos[pos["label_name"] != "hole"],
        pos[pos["label_name"] == "hole"].sample(n_holes, random_state=seed),
        tr[tr["binary_label"] == 0].sample(n_normal, random_state=seed),
    ]
    out = pd.concat([m[m["split"] != "train"], *keep])
    out.to_parquet(dest, index=False)
    log(f"pilot sample: {pd.concat(keep)['label_name'].value_counts().to_dict()}")


def stage_recipe():
    """GPU (T4 x2), or CPU with VI_DRY=1 as a plumbing check. VI_PLAN lists the jobs of each
    GPU, GPUs separated by ';', jobs as model:config, e.g. 'yolov8n:yolov8n_p,unet:unet_p;
    yolo26m:yolo26m_p'. Each job trains on the frozen split (VI_PILOT=1: the pilot sample),
    then scores the whole validation split; the alarm/tracker sweep runs afterwards on CPU.
    The test split is not touched here."""
    import pandas as pd
    import yaml

    pip_install("ultralytics>=8.4")
    dry = os.environ.get("VI_DRY") == "1"
    env = environment()
    if not dry and not env["cuda"]:
        raise SystemExit("no GPU: refusing to run GPU stage on CPU")
    archive = attach_data()
    plan = [
        [tuple(j.split(":")) for j in g.split(",") if j] for g in os.environ["VI_PLAN"].split(";")
    ]
    manifest = "data/manifest.parquet"
    if os.environ.get("VI_PILOT") == "1":
        pilot_manifest(REPO / manifest, REPO / "data/manifest_pilot.parquet")
        manifest = "data/manifest_pilot.parquet"
    runs, cfgdir = REPO / "runs_recipe", REPO / "configs/models"
    extra_score = []
    if dry:
        m = pd.read_parquet(REPO / manifest)
        m = m[m["split"] != "test"]
        parts = []
        for split, n_pos, n_neg in (("train", 40, 160), ("val", 20, 60)):
            g = m[m["split"] == split]
            parts += [
                g[g.binary_label == 1].sample(
                    min(n_pos, (g.binary_label == 1).sum()), random_state=0
                ),
                g[g.binary_label == 0].sample(
                    min(n_neg, (g.binary_label == 0).sum()), random_state=0
                ),
            ]
        manifest = "data/manifest_dry.parquet"
        pd.concat(parts).to_parquet(REPO / manifest, index=False)
        runs, cfgdir = SCRATCH / "dry_runs", SCRATCH / "dry_cfg"
        cfgdir.mkdir(parents=True, exist_ok=True)
        for _, c in (j for g in plan for j in g):
            cfg = yaml.safe_load((REPO / f"configs/models/{c}.yaml").read_text())
            cfg.update(epochs=1, imgsz=320, max_val_frames=40, num_workers=0)
            if "input_size" in cfg:
                cfg["input_size"] = [128, 96]
            (cfgdir / f"{c}.yaml").write_text(yaml.safe_dump(cfg))
        extra_score = ["--max-frames", "5"]
    out = REPO / "reports/recipe"
    device = "cpu" if dry else "0"  # each job sees one GPU through CUDA_VISIBLE_DEVICES
    jobs = []
    for group in plan:
        jl = []
        for model, c in group:
            d = runs / model / f"seed{SEED}"
            jl.append(
                (
                    "training/train",
                    ["--model", model, "--config", cfgdir / f"{c}.yaml", "--data", archive,
                     "--manifest", manifest, "--out", runs, "--seed", SEED, "--resume"],
                    {"VI_SCRATCH": str(SCRATCH / model)},  # parallel jobs: own export dir
                )
            )  # fmt: skip
            jl.append(
                (
                    "evaluation/sweep_alarm_thresholds",
                    ["--phase", "score", "--model", model, "--run", d, "--data", archive,
                     "--manifest", manifest, "--out", out / model, "--device", device,
                     *extra_score],
                    {},
                )
            )  # fmt: skip
        jobs.append(jl)
    # parallel jobs would otherwise download the same weights into REPO at the same moment
    w = sorted({yaml.safe_load((cfgdir / f"{c}.yaml").read_text()).get("weights")
                for g in plan for _, c in g} - {None} | {"yolo11n.pt"})  # fmt: skip
    run(
        sys.executable, "-c", f"from ultralytics import YOLO; [YOLO(w) for w in {w!r}]", check=False
    )
    on_gpus(jobs)
    models = [m for g in plan for m, _ in g]
    yolos = [m for m in models if is_yolo(m)]
    files = []
    for model in models:
        d, o = runs / model / f"seed{SEED}", out / model
        scores = o / f"sweep_{model}.json"
        files += [d / "summary.json", d / "train" / "results.csv", d / "history.json"]
        if not scores.exists():
            log(f"{model}: no validation scores, skipping the sweep")
            continue
        args = ["--yolo", scores]
        if not is_yolo(model):  # U-Net alone rows; the YOLO file only pairs frames
            ref = next(
                (
                    out / y / f"sweep_{y}.json"
                    for y in yolos
                    if (out / y / f"sweep_{y}.json").exists()
                ),
                None,
            )
            if ref is None:
                continue
            args = ["--yolo", ref, "--unet", scores]
        for grid in ([], ["--tracker-grid"]):
            py(
                "evaluation/sweep_alarm_thresholds", "--phase", "sweep", "--data", archive,
                "--manifest", manifest, *args, "--out", o, *extra_score, *grid,
                check=False,
            )  # fmt: skip
        files += [o / f for f in ("threshold_picks.csv", "tracker_picks.csv",
                                  "threshold_sweep_meta.json")]  # fmt: skip
    print_files(files)
    missing = [
        m for m in models
        if not (runs / m / f"seed{SEED}" / "summary.json").exists()
        or not (out / m / f"sweep_{m}.json").exists()
    ]  # fmt: skip
    if missing:  # a failed job must show as a failed kernel, so a status check is enough
        raise SystemExit(f"jobs without summary or validation scores: {missing}")


def stage_synth_samples():
    """CPU. Review sheet for the synthetic rare defects: each type drawn on real normal
    train frames, next to real validation examples of the same type (for comparison only;
    no val pixel is used to make synthetic data). Printed as base64 JPEG in the log."""
    import base64

    import cv2
    import numpy as np
    import pandas as pd

    from visioninspect.data.frames import FrameStore
    from visioninspect.data.synthetic_defects import TRAIN_TYPES, add_defect, montage

    environment()
    archive = attach_data()
    m = pd.read_parquet(REPO / "data/manifest.parquet")
    store = FrameStore(archive)
    rng = np.random.default_rng(SEED)
    # Half of each sheet on the brightest normal train frames (rare defects also occur on
    # bright fabric), half on random ones.
    pool = m[(m["split"] == "train") & (m["label_name"] == "normal")].sample(200, random_state=SEED)
    bright = pool.assign(b=[float(store.sample(r)[0].mean()) for _, r in pool.iterrows()])
    bright = bright.sort_values("b", ascending=False)
    n_each = 4
    out = REPO / "reports/synthetic"
    out.mkdir(parents=True, exist_ok=True)
    for k, kind in enumerate(TRAIN_TYPES):
        items = []
        real = m[(m["split"] == "val") & (m["label_name"] == kind)]
        for _, r in real.sample(min(2, len(real)), random_state=SEED).iterrows():
            img, mask, _ = store.sample(r)
            items.append((f"REAL val {kind}", img, mask))
        rows = list(bright.iloc[k * 2 : k * 2 + 2].iterrows())
        rows += list(bright.iloc[100 + k * 2 : 100 + k * 2 + 2].iterrows())
        for _, r in rows[:n_each]:
            img, _, _ = store.sample(r)
            syn, mask = add_defect(img, kind, rng)
            items.append((f"SYNTHETIC {kind}", syn, mask))
        sheet = montage(items, cols=1, width=500)
        f = out / f"{kind}.jpg"
        cv2.imwrite(str(f), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"=====BEGIN64 {f.name}=====")
        print(base64.b64encode(f.read_bytes()).decode())
        print(f"=====END64 {f.name}=====", flush=True)


def stage_anom_diag():
    """CPU. Per-sequence validation AUROC and mean normal score for every model with saved
    validation scores (diagnoses lighting/texture shift for the anomaly models)."""
    import pandas as pd

    environment()
    attach_data()
    for d in sorted(
        glob.glob("/kaggle/input/**/vi/runs/*/seed*/val_scores.parquet", recursive=True)
    ):
        dest = REPO / "runs" / Path(d).parent.parent.name / Path(d).parent.name
        dest.mkdir(parents=True, exist_ok=True)
        if not (dest / "val_scores.parquet").exists():
            shutil.copy(d, dest / "val_scores.parquet")
            log(f"scores {d}")
    per_sequence_report()
    f = REPO / "reports/metrics/per_sequence.csv"
    man = pd.read_parquet(REPO / "data/manifest.parquet")
    groups = man.groupby("sequence_id")[["grey_level", "texture", "split"]].first()
    df = pd.read_csv(f).merge(groups, left_on="sequence", right_index=True, how="left")
    df.to_csv(f, index=False)
    print_files([f])


def stage_miss():
    """CPU. Missed-event analysis and recall options on validation from the sweep shards."""
    environment()
    archive = attach_data()
    out = REPO / "reports/deploy"
    spec = {}
    for m, n in SWEEP_SHARDS.items():
        files = []
        for i in range(n):
            hits = glob.glob(f"/kaggle/input/**/sweep_{m}_{i}of{n}.json", recursive=True)
            if not hits:
                raise SystemExit(f"missing scoring shard {m} {i}/{n}")
            files.append(hits[0])
        spec[m] = ",".join(files)
    py(
        "evaluation/analyze_missed_events",
        "--yolo",
        spec["yolov8n"],
        "--unet",
        spec["unet"],
        "--data",
        archive,
        "--out",
        out,
    )
    print_files(
        [out / "val_events_detail.csv", out / "recall_options_best.csv", out / "recall_options.csv"]
    )


def stage_deploy():
    """CPU. Export YOLOv8n + U-Net to ONNX, parity, CPU speed, whole-validation replay of the
    deployed pipeline. ONNX files stay in this kernel's output (artifacts/deploy)."""
    pip_install("ultralytics>=8.3", "onnx>=1.16", "onnxruntime>=1.18")
    environment()
    archive = attach_data()
    copy_runs("/kaggle/input/**/vi/runs/*/seed*", ["yolov8n", "unet"])
    rep = REPO / "reports/deploy"
    py_env(
        {"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"},
        "deployment/build_deployment",
        "--yolo-run",
        REPO / "runs/yolov8n" / f"seed{SEED}",
        "--unet-run",
        REPO / "runs/unet" / f"seed{SEED}",
        "--data",
        archive,
        "--deploy",
        "configs/deploy.yaml",
        "--out",
        REPO / "artifacts/deploy",
        "--reports",
        rep,
        "--threads",
        "4",
    )
    for f in sorted((REPO / "artifacts/deploy").glob("*")):
        log(f"artifact {f.name}: {f.stat().st_size / 2**20:.1f} MB")
    print_files([rep / "deploy_report.json"])


def stage_deploy_test():
    """CPU. The frozen deployed setting, run once over the clean test split with the ONNX files
    from vi-deploy, plus demo MP4s of the test sequences with the most defect events."""
    pip_install("onnxruntime>=1.18")
    environment()
    archive = attach_data()
    onnx = {n: find_input(f"artifacts/deploy/{n}.onnx") for n in ("yolov8n", "unet")}
    if not all(onnx.values()):
        raise SystemExit(f"ONNX files missing ({onnx}): attach the vi-deploy kernel output")
    rep = REPO / "reports/deploy"
    py_env(
        {"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"},
        "deployment/evaluate_on_test",
        "--yolo",
        onnx["yolov8n"],
        "--unet",
        onnx["unet"],
        "--data",
        archive,
        "--deploy",
        "configs/deploy.yaml",
        "--reports",
        rep,
        "--threads",
        "4",
        "--videos",
        os.environ.get("VI_VIDEOS", "2"),
    )
    for f in sorted((rep / "video").glob("*")):
        log(f"video {f.name}: {f.stat().st_size / 2**20:.1f} MB")
    print_files([rep / "test_replay.json"])


def main():
    stage = sys.argv[1]
    t0 = time.time()
    try:
        globals()[f"stage_{stage}"]()
    finally:
        out = REPO / "reports/kaggle"
        out.mkdir(parents=True, exist_ok=True)
        LOG.append(f"stage {stage} wall {time.time() - t0:.0f}s")
        (out / f"{stage}_log.txt").write_text("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
