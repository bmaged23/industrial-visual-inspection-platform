"""Speed of the deployed ONNX models on this machine (GPU if available), no dataset needed.

Times YOLOv8n (every frame) and U-Net (flagged frames only) with the same pre/post-processing
as the service, on synthetic 800 x 640 frames (latency does not depend on frame content), and
the whole pipeline at the validation flag rate. Reports which execution provider really ran.

  python scripts/bench_onnx.py --yolo yolov8n.onnx --unet unet.onnx --out bench_gpu.json
"""

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np


def say(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def stats(lat):
    lat = np.array(lat)
    return {
        "frames": int(len(lat)),
        "p50_ms": float(np.percentile(lat, 50)),
        "p95_ms": float(np.percentile(lat, 95)),
        "p99_ms": float(np.percentile(lat, 99)),
        "mean_ms": float(lat.mean()),
        "fps_at_mean": float(1e3 / lat.mean()),
    }


def timed(fn, frames, warmup, n):
    for i in range(warmup):
        fn(frames[i % len(frames)])
    lat = []
    for i in range(n):
        t = time.perf_counter()
        fn(frames[i % len(frames)])
        lat.append(1e3 * (time.perf_counter() - t))
    return stats(lat)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--yolo", required=True)
    ap.add_argument("--unet")
    ap.add_argument("--deploy", default="configs/deploy.yaml")
    ap.add_argument("--providers", default="TensorrtExecutionProvider,CUDAExecutionProvider")
    ap.add_argument("--frames", type=int, default=500)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--flag-rate", type=float, default=89 / 13412, help="val flag rate")
    ap.add_argument("--out", default="reports/deploy/bench_local.json")
    a = ap.parse_args(argv)
    import onnxruntime as ort

    try:
        ort.preload_dlls()  # use CUDA/cuDNN from pip nvidia-* wheels (e.g. torch's) if present
    except Exception as e:
        say(f"preload_dlls: {e}")
    from visioninspect.inference.backends import OnnxBackend, Predictor, Thresholds
    from visioninspect.inference.pipeline import DeployConfig, InspectionPipeline, YoloOnnx

    cfg = DeployConfig.from_yaml(a.deploy)
    avail = ort.get_available_providers()
    want = [p for p in a.providers.split(",") if p in avail] + ["CPUExecutionProvider"]
    say(f"onnxruntime {ort.__version__}, available {avail}, trying {want}")
    rng = np.random.default_rng(0)
    frames = [(rng.random((640, 800)) * 60 + 90).astype(np.uint8) for _ in range(16)]
    rec = {
        "machine": platform.platform(),
        "processor": platform.processor(),
        "onnxruntime": ort.__version__,
        "available_providers": avail,
        "note": "synthetic 800x640 frames; model + pre/post-processing, excludes decode",
    }
    try:
        import subprocess

        rec["gpu"] = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=20,
        ).stdout.strip()
    except Exception:
        rec["gpu"] = None
    results = {}
    for label, providers in [("gpu", want), ("cpu", ["CPUExecutionProvider"])]:
        if label == "gpu" and want == ["CPUExecutionProvider"]:
            say("no GPU provider available; CPU only")
            continue
        r = {}
        try:
            y = YoloOnnx(a.yolo, cfg.yolo_input_hw, providers=providers)
            r["yolo_provider"] = y.sess.get_providers()[0]
            say(f"[{label}] YOLOv8n on {r['yolo_provider']}")
            r["yolov8n"] = timed(y, frames, a.warmup, a.frames)
            say(f"[{label}] YOLOv8n {r['yolov8n']}")
            u = None
            if a.unet:
                ub = OnnxBackend("unet", a.unet, cfg.unet_input_size, providers=providers)
                r["unet_provider"] = ub.sess.get_providers()[0]
                pu = Predictor(ub, "unet", Thresholds(None, cfg.unet_pixel_threshold))
                n = min(a.frames, 200 if label == "gpu" else 50)
                r["unet"] = timed(pu.predict, frames, min(a.warmup, 10), n)
                say(f"[{label}] U-Net on {r['unet_provider']} {r['unet']}")
                u = ub
            pipe = InspectionPipeline(y, u, cfg)
            every = max(int(round(1 / a.flag_rate)), 1) if a.flag_rate > 0 else 0
            lat = []
            for i in range(a.frames):
                g = frames[i % len(frames)]
                t = time.perf_counter()
                s, _, b = y(g)
                if every and i % every == 0 and u is not None:
                    pipe.outlines(g)
                pipe.tracker("bench").update(i, pipe.detections(g, i, b) if s >= 0.6 else [])
                lat.append(1e3 * (time.perf_counter() - t))
            r["pipeline_at_val_flag_rate"] = stats(lat)
            say(f"[{label}] pipeline {r['pipeline_at_val_flag_rate']}")
        except Exception as e:
            r["error"] = f"{type(e).__name__}: {e}"[:1500]
            say(f"[{label}] failed: {r['error']}")
        results[label] = r
    rec["results"] = results
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rec, indent=2))
    say(f"wrote {a.out}")
    print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()
