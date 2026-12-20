"""Hugging Face Space: the deployed VisionInspect pipeline on single frames or a short clip.

YOLOv8n screens the frame, U-Net outlines the defect on flagged frames, and on a sequence the
event tracker raises the alarm after 3 detections within 10 frames, exactly as deployed
(configs/deploy.yaml). Models are downloaded from the model repo named in VI_MODEL_REPO.
"""

import os
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
from huggingface_hub import hf_hub_download

from visioninspect.inference.pipeline import DeployConfig, load_pipeline
from visioninspect.postprocessing.overlays import SEVERITY_BGR

REPO = os.environ.get("VI_MODEL_REPO", "SPACE_MODEL_REPO")
files = {f: hf_hub_download(REPO, f) for f in ("yolov8n.onnx", "unet.onnx", "deploy.yaml")}
CFG = DeployConfig.from_yaml(files["deploy.yaml"])
PIPE = load_pipeline(files["yolov8n.onnx"], files["unet.onnx"], CFG, threads=2)
EXAMPLES = sorted(str(p) for p in Path("examples").glob("*.png"))


def annotate(gray, out):
    img = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    for r in out["regions"]:
        b, g, rr = SEVERITY_BGR.get(r["severity"], SEVERITY_BGR["unknown"])
        cv2.polylines(img, [np.array(r["outline"], np.int32)], True, (rr, g, b), 2)
    for b in out["boxes"]:
        x1, y1, x2, y2 = (int(v) for v in b["box"])
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 255, 0), 2)
        cv2.putText(
            img,
            f"{b['confidence']:.2f}",
            (x1, max(y1 - 4, 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 0),
            1,
            cv2.LINE_AA,
        )
    return img


def inspect(image):
    if image is None:
        return None, "Upload a frame."
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    out = PIPE.process(gray, "space-single", 0)
    PIPE.close("space-single")
    verdict = (
        f"DEFECT flagged (YOLOv8n {out['screen_score']:.2f} >= {CFG.yolo_threshold})"
        if out["flagged"]
        else f"No defect (YOLOv8n {out['screen_score']:.2f} < {CFG.yolo_threshold})"
    )
    lines = [verdict, f"{len(out['regions'])} U-Net region(s)"]
    lines += [f"- {r['severity']}: {r['area_percent']:.2f}% of the frame" for r in out["regions"]]
    lines.append(f"Time: {out['timing_ms']['total']:.0f} ms on the Space CPU")
    lines.append("A single frame never raises an alarm: alarms need 3 detections in 10 frames.")
    return annotate(gray, out), "\n".join(lines)


with gr.Blocks(title="VisionInspect: fabric defect inspection") as demo:
    gr.Markdown(
        "# VisionInspect: fabric defect inspection\n"
        "YOLOv8n screens each frame; U-Net outlines the defect on flagged frames. "
        "Trained on [TSFabrics](https://doi.org/10.6084/m9.figshare.29573381) (CC BY 4.0). "
        f"Models: [{REPO}](https://huggingface.co/{REPO}). Honest limits are in the model card."
    )
    with gr.Row():
        inp = gr.Image(label="Fabric frame (grayscale, 800 x 640)", type="numpy", image_mode="L")
        out = gr.Image(label="Yellow: YOLOv8n box. Colour: U-Net outline by severity")
    txt = gr.Textbox(label="Result", lines=6)
    gr.Button("Inspect", variant="primary").click(inspect, inp, [out, txt])
    if EXAMPLES:
        gr.Examples(EXAMPLES, inp, [out, txt], inspect, cache_examples=False)

if __name__ == "__main__":
    demo.launch()
