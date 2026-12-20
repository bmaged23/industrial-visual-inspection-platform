"""The model regression gate on a tiny synthetic clip with stand-in ONNX models."""

import json
import shutil

import cv2
import numpy as np
import pytest
from conftest import load_script  # noqa: E402

pytest.importorskip("onnxruntime")
pytest.importorskip("onnx")


def _clip(root):
    """Two sequences of 800x640 frames: bright frames with a centred mask are defects."""
    for seq, defects in (("A_1", range(10, 20)), ("B_1", ())):
        d = root / "clip" / seq
        (d / "masks").mkdir(parents=True)
        rows = ["frame,FileName,Label"]
        for f in range(40):
            bad = f in defects
            cv2.imwrite(str(d / f"{f:06d}.png"), np.full((640, 800), 230 if bad else 20, np.uint8))
            if bad:
                m = np.zeros((640, 800), np.uint8)
                m[250:390, 310:490] = 255
                cv2.imwrite(str(d / "masks" / f"{f:06d}.png"), m)
            rows.append(f"{f},{f:06d}.jpg,{4 if bad else 1}")
        (d / "labels.csv").write_text("\n".join(rows) + "\n")
    return root


def test_regression_gate_pass_and_fail(tmp_path):
    std = load_script("scripts/deployment/make_standin_models.py")
    gate = load_script("scripts/evaluation/regression_gate.py")
    models = tmp_path / "m"
    models.mkdir()
    std.yolo_standin(models / "yolov8n.onnx", (512, 640))
    std.unet_standin(models / "unet.onnx", (512, 640))
    clip = _clip(tmp_path / "c")
    shutil.make_archive(str(tmp_path / "eval_clip"), "zip", clip)
    args = [
        "--clip", str(tmp_path / "eval_clip.zip"), "--yolo", str(models / "yolov8n.onnx"),
        "--unet", str(models / "unet.onnx"), "--baseline", str(tmp_path / "base.json"),
        "--report", str(tmp_path / "rep.json"),
    ]  # fmt: skip
    assert gate.main([*args, "--write-baseline"]) == 0
    base = json.loads((tmp_path / "base.json").read_text())
    assert base["events_true"] == 1 and base["events_caught"] == 1
    assert base["frame_auroc"] == 1.0
    assert gate.main(args) == 0  # same models, same clip: every gate passes, zero drift

    base["events_caught"] = 3  # a better baseline: the gate must fail
    (tmp_path / "base.json").write_text(json.dumps(base))
    assert gate.main(args) == 1
    assert json.loads((tmp_path / "rep.json").read_text())["passed"] is False
