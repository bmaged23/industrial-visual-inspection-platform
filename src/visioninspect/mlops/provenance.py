"""Environment, hardware and code provenance recorded with every run (spec page 2)."""

from __future__ import annotations

import importlib.metadata as md
import os
import platform
import subprocess
import sys
from datetime import UTC, datetime


def git_sha() -> str | None:
    if os.environ.get("VI_GIT_SHA"):  # code bundles shipped to Kaggle carry no .git
        return os.environ["VI_GIT_SHA"]
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return None


def environment() -> dict:
    env = {
        "utc": datetime.now(UTC).isoformat(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "git_sha": git_sha(),
        "packages": {},
    }
    for pkg in (
        "numpy",
        "opencv-python-headless",
        "torch",
        "torchvision",
        "ultralytics",
        "anomalib",
        "onnxruntime",
    ):
        try:
            env["packages"][pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            pass
    try:
        import torch

        env["cuda"] = torch.version.cuda if torch.cuda.is_available() else None
        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return env
