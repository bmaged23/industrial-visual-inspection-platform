"""ONNX export, parity checks and latency benchmarks (spec M6.1-M6.2).

Export failures are returned as explicit N/A records with the error, never as speedups.
TensorRT and OpenVINO are attempted only where their runtimes are installed.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from visioninspect.mlops.provenance import environment


def export_onnx(model_name: str, backend, path: str | Path, opset: int = 17) -> dict:
    """Export the backend's torch model; returns a record with opset, flags and status."""
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = backend.input_size
    dummy = torch.zeros(1, 3, h, w)
    model = backend.model.cpu().eval()
    names = (
        ["score"]
        if model_name == "resnet18"
        else (["map"] if model_name == "unet" else ["score", "map"])
    )
    rec = {
        "model": model_name,
        "path": str(path),
        "opset": opset,
        "input": [1, 3, h, w],
        "outputs": names,
        "dynamic_axes": None,
    }
    try:
        torch.onnx.export(
            model,
            dummy,
            str(path),
            opset_version=opset,
            input_names=["image"],
            output_names=names,
            dynamo=False,
        )
        rec["status"] = "ok"
    except Exception as e:  # recorded, not hidden
        rec.update(status="N/A", error=f"{type(e).__name__}: {e}"[:2000])
    return rec


def parity(torch_backend, onnx_backend, frames: list[np.ndarray]) -> dict:
    """Max absolute score and map differences between backends on the same inputs."""
    from visioninspect.inference.backends import preprocess

    ds, dm = [], []
    for g in frames:
        x, _ = preprocess(g, torch_backend.input_size)
        s1, m1 = torch_backend(x)
        s2, m2 = onnx_backend(x)
        if s1 is not None and s2 is not None:
            ds.append(abs(s1 - s2))
        if m1 is not None and m2 is not None:
            dm.append(float(np.abs(m1 - m2).max()))
    return {
        "frames": len(frames),
        "max_score_abs_diff": max(ds) if ds else None,
        "max_map_abs_diff": max(dm) if dm else None,
    }


def benchmark(predict, frames: list[np.ndarray], warmup: int = 100, timed: int = 1000) -> dict:
    """Batch-1 latency of ``predict(gray)``. Cycles through ``frames``; reports p50/p95/p99.

    ``predict`` must include every stage being measured (and synchronise the GPU).
    """
    n = len(frames)
    for i in range(warmup):
        predict(frames[i % n])
    lat = []
    t0 = time.perf_counter()
    for i in range(timed):
        s = time.perf_counter()
        predict(frames[i % n])
        lat.append(1e3 * (time.perf_counter() - s))
    wall = time.perf_counter() - t0
    lat = np.array(lat)
    return {
        "warmup": warmup,
        "timed_frames": timed,
        "p50_ms": float(np.percentile(lat, 50)),
        "p95_ms": float(np.percentile(lat, 95)),
        "p99_ms": float(np.percentile(lat, 99)),
        "mean_ms": float(lat.mean()),
        "sustained_fps": timed / wall,
        "environment": environment(),
    }


def write(rec: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(rec, indent=2, default=str))
