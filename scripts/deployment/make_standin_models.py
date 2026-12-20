"""Write tiny stand-in ONNX models with the deployed models' input/output layout.

CI uses them to build and smoke-test the deploy image without the real weights (those live
in a GitHub Release). Only ``onnx`` and ``numpy`` are needed, no PyTorch.

- ``yolov8n.onnx``: input ``images`` (1, 3, H, W), output ``output0`` (1, 5, 2): two boxes
  whose confidence is the frame's mean brightness (same layout as the exported detector).
- ``unet.onnx``: input (1, 3, H, W), output logits (1, 1, H, W).
- ``example_standin.png``: a bright frame, so the stand-in screen flags it.

    python scripts/deployment/make_standin_models.py --out artifacts/deploy
"""

from __future__ import annotations

import argparse
import zlib
from pathlib import Path

import numpy as np
import onnx
import yaml
from onnx import TensorProto, helper, numpy_helper

OPSET = 17


def _save(graph, path: Path) -> None:
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def yolo_standin(path: Path, hw: tuple[int, int]) -> None:
    h, w = hw
    box = np.array([[w / 2, w / 4], [h / 2, h / 4], [w / 4, 8.0], [h / 4, 8.0]], np.float32)
    nodes = [
        helper.make_node("ReduceMean", ["images"], ["m"], axes=[1, 2, 3], keepdims=1),
        helper.make_node("Reshape", ["m", "s111"], ["m1"]),
        helper.make_node("Expand", ["m1", "s112"], ["conf"]),
        helper.make_node("Concat", ["box", "conf"], ["output0"], axis=1),
    ]
    inits = [
        numpy_helper.from_array(box[None], "box"),
        numpy_helper.from_array(np.array([1, 1, 1], np.int64), "s111"),
        numpy_helper.from_array(np.array([1, 1, 2], np.int64), "s112"),
    ]
    graph = helper.make_graph(
        nodes,
        "yolo_standin",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, h, w])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 5, 2])],
        inits,
    )
    _save(graph, path)


def unet_standin(path: Path, hw: tuple[int, int]) -> None:
    h, w = hw
    nodes = [
        helper.make_node("ReduceMean", ["input"], ["m"], axes=[1], keepdims=1),
        helper.make_node("Mul", ["m", "k"], ["logits"]),
    ]
    graph = helper.make_graph(
        nodes,
        "unet_standin",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, h, w])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 1, h, w])],
        [numpy_helper.from_array(np.array(4.0, np.float32), "k")],
    )
    _save(graph, path)


def write_png(path: Path, gray: np.ndarray) -> None:
    """Minimal grayscale PNG writer (keeps this script free of OpenCV)."""
    import struct

    h, w = gray.shape
    raw = b"".join(b"\x00" + gray[r].tobytes() for r in range(h))

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)
    body = chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + body)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="artifacts/deploy")
    ap.add_argument("--deploy", default="configs/deploy.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.deploy).read_text()) or {}
    yolo_hw = tuple(cfg.get("yolo_input_hw", (512, 640)))
    uw, uh = cfg.get("unet_input_size", (640, 512))  # (width, height)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    yolo_standin(out / "yolov8n.onnx", yolo_hw)
    unet_standin(out / "unet.onnx", (uh, uw))
    write_png(out / "example_standin.png", np.full((640, 800), 230, np.uint8))
    print(f"stand-in models in {out}: yolo {yolo_hw}, unet {(uh, uw)}")


if __name__ == "__main__":
    main()
