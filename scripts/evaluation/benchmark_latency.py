"""Batch-1 end-to-end latency and throughput (spec M6.2). Run on the target hardware.

  python scripts/evaluation/benchmark_latency.py --model unet \
      --checkpoint runs/unet/seed42/best.pt \
      --data TSfabrics.zip --manifest data/manifest.parquet [--onnx artifacts/onnx/unet.onnx]
"""

import argparse
from pathlib import Path

import pandas as pd

from visioninspect.data.frames import FrameStore
from visioninspect.inference.backends import OnnxBackend, Predictor, TorchBackend, load_backend
from visioninspect.inference.onnx_export import benchmark, write


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--checkpoint", help="checkpoint file (or give --run)")
    ap.add_argument("--run", help="training run directory; picks the right backend")
    ap.add_argument("--onnx")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--data", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--frames", type=int, default=1000)
    ap.add_argument("--out", required=True, help="benchmark.json path")
    a = ap.parse_args(argv)
    if not (a.run or a.checkpoint):
        ap.error("give --checkpoint or --run")
    tb = (
        load_backend(a.model, a.run, a.device)
        if a.run
        else TorchBackend(a.model, a.checkpoint, a.device)
    )
    backend = OnnxBackend(a.model, a.onnx, tb.input_size) if a.onnx else tb
    pred = Predictor(backend, a.model)
    df = pd.read_parquet(a.manifest)
    store = FrameStore(a.data)
    frames = [store.image(p) for p in df[df["split"] == "val"]["image_path"].head(200)]
    rec = benchmark(lambda g: pred.predict(g), frames, a.warmup, a.frames)
    rec |= {
        "model": a.model,
        "backend": backend.name,
        "device": a.device,
        "fps": rec["sustained_fps"],
        "p95_latency_ms": rec["p95_ms"],
        "note": "model + pre/post-processing; excludes decode, tracking and render",
    }
    write(rec, Path(a.out))
    print({k: v for k, v in rec.items() if k != "environment"})


if __name__ == "__main__":
    main()
