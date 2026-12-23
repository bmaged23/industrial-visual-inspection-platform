"""Build Kaggle script kernels that run kaggle/runner.py stages on a pinned code snapshot.

python kaggle/build_kernels.py --user bolamaged --out build/kaggle
kaggle kernels push -p build/kaggle/vi-data

The committed HEAD (src, scripts, configs, kaggle, pyproject.toml) is embedded in each kernel
as a base64 tarball, so no GitHub token is needed on Kaggle and every run names its commit.
"""

import argparse
import base64
import json
import os
import subprocess
from pathlib import Path

STAGES = {
    # slug: (stage, title, gpu, needs data kernel)
    "vi-data": ("data", "VI Data", False, False),
    "vi-padim": ("padim", "VI PaDiM", False, True),
    "vi-gpu-supervised": ("gpu_sup", "VI GPU Supervised", True, True),
    "vi-gpu-anom": ("gpu_anom", "VI GPU Anom", True, True),
    "vi-eval": ("eval", "VI Eval", False, True),
    "vi-dry-effad": ("dry_effad", "VI Dry EffAD", False, True),
    "vi-gpu-effad": ("gpu_anom", "VI GPU EffAD", True, True),
    "vi-post-unet": ("post", "VI Post UNet", False, True),
    "vi-post-padim": ("post", "VI Post PaDiM", False, True),
    "vi-post-resnet18": ("post", "VI Post ResNet18", False, True),
    "vi-post-patchcore": ("post", "VI Post PatchCore", False, True),
    "vi-post-yolov8n": ("post", "VI Post YOLOv8n", False, True),
    "vi-post-effad": ("post", "VI Post EffAD", False, True),
    "vi-final": ("final", "VI Final", False, True),
    "vi-gpu-eval": ("gpu_eval", "VI GPU Eval", True, True),
    "vi-dry-test": ("dry_test", "VI Dry Test", False, True),
    "vi-gpu-test": ("gpu_test", "VI GPU Test", True, True),
    "vi-dry-final": ("final_jobs", "VI Dry Final", False, True),
    "vi-final-a": ("final_jobs", "VI Final A", True, True),
    "vi-final-b": ("final_jobs", "VI Final B", True, True),
    "vi-cpu-unet": ("final_jobs", "VI CPU UNet", False, True),
    "vi-cpu-padim": ("final_jobs", "VI CPU PaDiM", False, True),
    "vi-cpu-resnet18": ("final_jobs", "VI CPU ResNet18", False, True),
    "vi-cpu-yolov8n": ("final_jobs", "VI CPU YOLOv8n", False, True),
    "vi-cpu-effad": ("final_jobs", "VI CPU EffAD", False, True),
    "vi-gpu-patchcore": ("final_jobs", "VI GPU PatchCore", True, True),
    "vi-gpu-final4": ("final_jobs", "VI GPU Final4", True, True),
    "vi-cpu-pc-calib": ("pc_calib", "VI CPU PC Calib", False, True),
    **{f"vi-cpu-pc-{k}": ("pc_shards", f"VI CPU PC {k}", False, True) for k in range(5)},
    "vi-cpu-pc-merge": ("pc_merge", "VI CPU PC Merge", False, True),
    **{f"vi-thr-yolo-{i}": ("thr_score", f"VI Thr YOLO {i}", False, True) for i in range(2)},
    **{f"vi-thr-unet-{i}": ("thr_score", f"VI Thr UNet {i}", False, True) for i in range(3)},
    "vi-thr-sweep": ("thr_sweep", "VI Thr Sweep", False, True),
    "vi-deploy": ("deploy", "VI Deploy", False, True),
    "vi-miss": ("miss", "VI Miss Analysis", False, True),
    "vi-deploy-test": ("deploy_test", "VI Deploy Test", False, True),
    "vi-dry-yolo26": ("dry_yolo26", "VI Dry YOLO26", False, True),
    "vi-anom-diag": ("anom_diag", "VI Anom Diag", False, True),
    **{f"vi-cpu-yolo26{k}": ("cpu_yolo26", f"VI CPU YOLO26{k}", False, True) for k in "nsml"},
    "vi-gpu-yolo26n": ("gpu_yolo26", "VI GPU YOLO26n", True, True),
    "vi-gpu-yolo26s": ("gpu_yolo26", "VI GPU YOLO26s", True, True),
    "vi-gpu-yolo26m": ("gpu_yolo26", "VI GPU YOLO26m", True, True),
    "vi-gpu-yolo26l": ("gpu_yolo26", "VI GPU YOLO26l", True, True),
    "vi-dry-pilot": ("recipe", "VI Dry Pilot", False, True),
    "vi-gpu-pilot": ("recipe", "VI GPU Pilot", True, True),
    "vi-dry-full": ("recipe", "VI Dry Full", False, True),
    "vi-gpu-full": ("recipe", "VI GPU Full", True, True),
    "vi-synth-samples": ("synth_samples", "VI Synth Samples", False, True),
    "vi-padim-assist": ("padim_assist", "VI PaDiM Assist", False, True),
}
# GPU 0: YOLOv8n then YOLO26n; GPU 1: YOLO26m then U-Net (balanced wall time)
PILOT_PLAN = "yolov8n:yolov8n_p,yolo26n:yolo26n_p;yolo26m:yolo26m_p,unet:unet_p"
# Full training of the pilot winner (VI_FULL_MODEL at build time): without synthetic frames
# on one T4, with them on the other.
_FULL = os.environ.get("VI_FULL_MODEL", "yolov8n")
FULL_PLAN = f"{_FULL}_full:{_FULL}_full;{_FULL}_full_syn:{_FULL}_full_syn"
ENV = {
    "vi-gpu-effad": {"VI_MODELS": "efficientad"},
    "vi-post-unet": {"VI_MODELS": "unet"},
    "vi-post-padim": {"VI_MODELS": "padim"},
    "vi-post-resnet18": {"VI_MODELS": "resnet18"},
    "vi-post-patchcore": {"VI_MODELS": "patchcore", "VI_CORRUPTIONS": "none"},  # slow on CPU
    "vi-post-yolov8n": {"VI_MODELS": "yolov8n"},
    "vi-post-effad": {"VI_MODELS": "efficient_ad"},
    "vi-dry-final": {"VI_DRY": "1"},
    "vi-final-a": {"VI_MODELS": "patchcore,yolov8n"},
    "vi-final-b": {"VI_MODELS": "efficient_ad,unet"},
    "vi-cpu-unet": {"VI_MODELS": "unet", "VI_DEVICE": "cpu"},
    "vi-cpu-padim": {"VI_MODELS": "padim", "VI_DEVICE": "cpu"},
    "vi-cpu-resnet18": {"VI_MODELS": "resnet18", "VI_DEVICE": "cpu"},
    "vi-cpu-yolov8n": {"VI_MODELS": "yolov8n", "VI_DEVICE": "cpu"},
    "vi-cpu-effad": {"VI_MODELS": "efficient_ad", "VI_DEVICE": "cpu"},
    "vi-gpu-patchcore": {"VI_MODELS": "patchcore"},
    "vi-gpu-final4": {"VI_MODELS": "patchcore,efficient_ad,unet,yolov8n"},
    **{f"vi-cpu-pc-{k}": {"VI_PC_SESSION": str(k), "VI_PC_CONDS": "clean"} for k in range(5)},
    "vi-cpu-pc-merge": {"VI_PC_CONDS": "clean"},
    **{f"vi-thr-yolo-{i}": {"VI_MODEL": "yolov8n", "VI_SHARD": f"{i}/2"} for i in range(2)},
    **{f"vi-thr-unet-{i}": {"VI_MODEL": "unet", "VI_SHARD": f"{i}/3"} for i in range(3)},
    "vi-dry-yolo26": {"VI_MODELS": "yolo26n,yolo26s,yolo26m,yolo26l"},
    **{f"vi-gpu-yolo26{k}": {"VI_MODELS": f"yolo26{k}"} for k in "nsml"},
    **{f"vi-cpu-yolo26{k}": {"VI_MODELS": f"yolo26{k}"} for k in "nsml"},
    "vi-dry-pilot": {"VI_PLAN": PILOT_PLAN, "VI_PILOT": "1", "VI_DRY": "1"},
    "vi-gpu-pilot": {"VI_PLAN": PILOT_PLAN, "VI_PILOT": "1"},
    "vi-dry-full": {"VI_PLAN": FULL_PLAN, "VI_DRY": "1"},
    "vi-gpu-full": {"VI_PLAN": FULL_PLAN},
}
POST = [k for k in STAGES if k.startswith("vi-post-")]
EXTRA_SOURCES = {
    "vi-post-effad": ["vi-gpu-effad"],
    "vi-padim-assist": ["vi-thr-yolo-0", "vi-thr-yolo-1", "vi-cpu-padim"],
}  # vi-eval drops Anomalib .ckpt files
EVAL_SOURCES = ["vi-padim", "vi-gpu-supervised", "vi-gpu-anom", "vi-gpu-effad"]

TEMPLATE = """# Generated by kaggle/build_kernels.py at commit {sha}. Do not edit on Kaggle.
import base64, io, os, subprocess, sys, tarfile
WORK = "/kaggle/working"
os.makedirs(f"{{WORK}}/vi", exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(BUNDLE)), mode="r:gz").extractall(f"{{WORK}}/vi")
os.environ["VI_GIT_SHA"] = "{sha}"
os.environ.update({env})
os.environ["PYTHONPATH"] = f"{{WORK}}/vi/src"
cmd = [sys.executable, "kaggle/runner.py", "{stage}"]
sys.exit(subprocess.run(cmd, cwd=f"{{WORK}}/vi").returncode)
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--user", required=True)
    ap.add_argument("--out", default="build/kaggle")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    if subprocess.run(
        [
            "git",
            "diff",
            "--quiet",
            "HEAD",
            "--",
            "src",
            "scripts",
            "configs",
            "kaggle",
            "pyproject.toml",
        ]
    ).returncode:
        raise SystemExit("commit your changes first: kernels must run a committed snapshot")
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    tar = subprocess.check_output(
        [
            "git",
            "archive",
            "--format=tar.gz",
            "HEAD",
            "src",
            "scripts",
            "configs",
            "kaggle",
            "pyproject.toml",
        ]
    )
    bundle = base64.b64encode(tar).decode()
    for slug, (stage, title, gpu, needs_data) in STAGES.items():
        if a.only and slug not in a.only:
            continue
        d = Path(a.out) / slug
        d.mkdir(parents=True, exist_ok=True)
        code = f"{slug.replace('-', '_')}.py"
        (d / code).write_text(
            f'BUNDLE = "{bundle}"\n'
            + TEMPLATE.format(sha=sha, stage=stage, env=repr(ENV.get(slug, {})))
        )
        meta = {
            "id": f"{a.user}/{slug}",
            "title": title,
            "code_file": code,
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": gpu,
            "enable_tpu": False,
            "enable_internet": True,
            "dataset_sources": [],
            "kernel_sources": ([f"{a.user}/vi-data"] if needs_data else [])
            + (
                [f"{a.user}/{k}" for k in EVAL_SOURCES]
                if stage in ("eval", "gpu_eval", "final_jobs")
                else []
            )
            + ([f"{a.user}/vi-eval"] if stage in ("post", "final") else [])
            + ([f"{a.user}/vi-gpu-eval"] if stage in ("dry_test", "gpu_test") else [])
            + ([f"{a.user}/vi-deploy"] if stage == "deploy_test" else [])
            + ([f"{a.user}/vi-gpu-anom"] if stage in ("pc_calib", "pc_shards") else [])
            + ([f"{a.user}/vi-cpu-pc-calib"] if stage in ("pc_shards", "pc_merge") else [])
            + ([f"{a.user}/vi-cpu-pc-{k}" for k in range(5)] if stage == "pc_merge" else [])
            + (
                [f"{a.user}/vi-final-a", f"{a.user}/vi-final-b"]
                if stage in ("thr_score", "deploy")
                else []
            )
            + (
                [f"{a.user}/vi-thr-yolo-{i}" for i in range(2)]
                + [f"{a.user}/vi-thr-unet-{i}" for i in range(3)]
                if stage in ("thr_sweep", "miss")
                else []
            )
            + ([f"{a.user}/{k}" for k in POST] if stage == "final" else [])
            + (
                [f"{a.user}/vi-cpu-padim", f"{a.user}/vi-cpu-resnet18"]
                if stage == "anom_diag"
                else []
            )
            + [f"{a.user}/{k}" for k in EXTRA_SOURCES.get(slug, [])],
            "competition_sources": [],
            "model_sources": [],
        }
        if gpu:
            meta["machine_shape"] = "NvidiaTeslaT4"
        (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
        print(f"{d}: stage {stage}, gpu={gpu}, {len(tar) / 1e3:.0f} kB bundle, commit {sha[:8]}")


if __name__ == "__main__":
    main()
