"""Export a trained model to ONNX and check parity against PyTorch (spec M6.1-M6.2).

  python scripts/deployment/export_onnx.py --model unet --checkpoint runs/unet/seed42/best.pt \
      --data TSfabrics.zip --manifest data/manifest.parquet --out artifacts/onnx
"""

import argparse
from pathlib import Path

import pandas as pd

from visioninspect.data.frames import FrameStore
from visioninspect.inference.backends import OnnxBackend, TorchBackend
from visioninspect.inference.onnx_export import export_onnx, parity, write


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", default="artifacts/onnx")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--parity-frames", type=int, default=16)
    a = ap.parse_args(argv)
    tb = TorchBackend(a.model, a.checkpoint)
    rec = export_onnx(a.model, tb, Path(a.out) / f"{a.model}.onnx", a.opset)
    if rec["status"] == "ok":
        import onnxruntime

        rec["onnxruntime"] = onnxruntime.__version__
        ob = OnnxBackend(a.model, rec["path"], tb.input_size)
        df = pd.read_parquet(a.manifest)
        store = FrameStore(a.data)
        frames = [
            store.image(p) for p in df[df["split"] == "val"]["image_path"].head(a.parity_frames)
        ]
        rec["parity"] = parity(tb, ob, frames)
    write(rec, Path(a.out) / f"{a.model}_export.json")
    print(rec)


if __name__ == "__main__":
    main()
