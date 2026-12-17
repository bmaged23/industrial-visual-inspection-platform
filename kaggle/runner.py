"""Stage runner executed inside Kaggle kernels (built by scripts/kaggle_build.py).

Stages
  data      CPU. Download + MD5, inventory, split, mask audit, full pixel decode, review sheets,
            then a tiny real-data dry run of every model so GPU sessions never hit a code bug.
  padim     CPU. Full PaDiM fit on all normal training frames, then calibration.
  gpu_sup   GPU. ResNet-18, U-Net, YOLOv8n, then calibration.
  gpu_anom  GPU. PatchCore, EfficientAD, then calibration.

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
    py("inventory", "--archive", archive)
    py("prepare")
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
        py("calibrate", "--model", model, "--run", d, check=False)


def train(model, archive, *extra, check=True):
    rc = py(
        "train",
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
    py("download", "--dest", WORK)
    build_manifest(archive)
    py("audit_masks", "--archive", archive)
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
        if model == "yolov8n":
            cfg["imgsz"] = 320
        p = cfgdir / f"{model}.yaml"
        p.write_text(yaml.safe_dump(cfg))
        t = time.time()
        rc = py(
            "train",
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
            py("finish_yolo", "--run", d, "--data", archive, check=False)
    # Runs trained before the cleaning rule: re-score pixel metrics with cleaned masks.
    for d in sorted((REPO / "runs").glob("unet/seed*")):
        summ = json.loads((d / "summary.json").read_text())
        if (d / "best.pt").exists() and not summ.get("cleaned_annotations"):
            py("rescore", "--run", d, "--data", archive, check=False)
    thr = REPO / "configs/thresholds.yaml"
    for t in sorted(glob.glob("/kaggle/input/**/vi/configs/thresholds.yaml", recursive=True)):
        log(f"thresholds from {t}")
    for d in sorted((REPO / "runs").glob("*/seed*")):
        calibrate(d.parent.name)
    py("evaluate", "--seed", SEED, check=False)
    try:
        per_sequence_report()
    except Exception as e:  # diagnostic only; never block the report printout
        log(f"per-sequence report failed: {e!r}")
    files = sorted((REPO / "reports/metrics").glob("*")) + [thr]
    files += sorted((REPO / "runs").glob("*/seed*/summary.json"))
    files += sorted((REPO / "runs").glob("*/seed*/train/results.csv"))
    for f in files:
        if f.exists() and f.stat().st_size < 2_000_000:
            print(f"=====BEGIN {f.relative_to(REPO)}=====")
            print(f.read_text())
            print(f"=====END {f.relative_to(REPO)}=====", flush=True)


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
