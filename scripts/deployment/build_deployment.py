"""Build and check the deployed pipeline (YOLOv8n screening + U-Net outlines) on validation.

Steps, each logged with timings:
  1. export YOLOv8n (Ultralytics, static rectangular input) and U-Net to ONNX
  2. parity on validation frames: ONNX vs PyTorch scores, flags at the alarm threshold, boxes
     and U-Net maps
  3. CPU speed: each model alone (PyTorch and ONNX) and the whole pipeline per frame
  4. replay of the whole validation split through the ONNX pipeline, frame by frame in order,
     scored with the same event matching as the threshold sweep (expected on validation:
     18 of 26 events, 2 false events for the recommended setting)

Never reads the test split.

  python scripts/deployment/build_deployment.py --yolo-run runs/yolov8n/seed42 \
      --unet-run runs/unet/seed42 \
      --data TSfabrics.zip --manifest data/manifest.parquet --deploy configs/deploy.yaml
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from visioninspect.data.frames import FrameStore
from visioninspect.evaluation.deployment import replay_pipeline, score_replay
from visioninspect.evaluation.events import ground_truth_events
from visioninspect.inference.backends import (
    OnnxBackend,
    Predictor,
    Thresholds,
    TorchBackend,
    YoloBackend,
)
from visioninspect.inference.onnx_export import benchmark, export_onnx, parity
from visioninspect.inference.pipeline import (
    DeployConfig,
    InspectionPipeline,
    YoloOnnx,
    ort_session,
    rect_shape,
)
from visioninspect.metrics.overlap import box_iou
from visioninspect.utils import say


def export_yolo(run: Path, out: Path, hw, opset: int) -> dict:
    from ultralytics import YOLO

    t = time.time()
    rec = {"model": "yolov8n", "input": [1, 3, *hw], "opset": opset}
    try:
        f = YOLO(str(run / "train/weights/best.pt")).export(
            format="onnx", imgsz=list(hw), opset=opset, simplify=False, dynamic=False
        )
        shutil.copy(f, out / "yolov8n.onnx")
        rec.update(status="ok", path=str(out / "yolov8n.onnx"))
    except Exception as e:  # recorded, not hidden
        rec.update(status="N/A", error=f"{type(e).__name__}: {e}"[:2000])
    rec["seconds"] = time.time() - t
    say(f"YOLOv8n export: {rec['status']} in {rec['seconds']:.0f}s")
    return rec


def yolo_parity(torch_yolo, onnx_yolo, frames, thr) -> dict:
    ds, agree, box_iou_min, nbox_diff = [], 0, [], 0
    for g in frames:
        s1, _, b1 = torch_yolo(g)
        s2, _, b2 = onnx_yolo(g)
        ds.append(abs(s1 - s2))
        agree += int((s1 >= thr) == (s2 >= thr))
        k1 = [b for b, c in b1 if c >= thr]
        k2 = [b for b, c in b2 if c >= thr]
        nbox_diff += int(len(k1) != len(k2))
        if k1 and k2:
            iou = box_iou(np.array(k1), np.array(k2))
            box_iou_min.append(float(iou.max(1).min()))
    return {
        "frames": len(frames),
        "max_score_abs_diff": float(max(ds)),
        "mean_score_abs_diff": float(np.mean(ds)),
        "flag_agreement_at_threshold": agree / len(frames),
        "frames_with_different_box_count": nbox_diff,
        "min_best_box_iou": min(box_iou_min) if box_iou_min else None,
    }


def unet_region_parity(torch_unet, onnx_unet, frames, pixel) -> dict:
    p1 = Predictor(torch_unet, "unet", Thresholds(None, pixel))
    p2 = Predictor(onnx_unet, "unet", Thresholds(None, pixel))
    diff_px = []
    for g in frames:
        m1, m2 = p1.predict(g).binary_mask, p2.predict(g).binary_mask
        diff_px.append(int((m1 != m2).sum()))
    return {"frames": len(frames), "max_mask_pixels_different": max(diff_px)}


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--yolo-run", required=True)
    ap.add_argument("--unet-run", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--manifest", default="data/manifest.parquet")
    ap.add_argument("--deploy", default="configs/deploy.yaml")
    ap.add_argument("--out", default="artifacts/deploy", help="ONNX files")
    ap.add_argument("--reports", default="reports/deploy")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--parity-frames", type=int, default=300)
    ap.add_argument("--bench-frames", type=int, default=300)
    ap.add_argument("--skip-replay", action="store_true")
    ap.add_argument("--max-frames", type=int, help="debug: first N val frames only")
    a = ap.parse_args(argv)
    import torch

    torch.set_num_threads(a.threads)
    out, rep = Path(a.out), Path(a.reports)
    out.mkdir(parents=True, exist_ok=True)
    rep.mkdir(parents=True, exist_ok=True)
    cfg = DeployConfig.from_yaml(a.deploy)
    man = pd.read_parquet(a.manifest)
    val = man[man["split"] == "val"]  # the test split is never read here
    if a.max_frames:
        val = val.sort_values(["sequence_id", "frame_index"]).head(a.max_frames)
    store = FrameStore(a.data)
    frame_hw = store.sample(val.iloc[0])[0].shape[:2]
    hw = rect_shape(frame_hw, 640)
    if tuple(hw) != tuple(cfg.yolo_input_hw):
        raise SystemExit(f"deploy config yolo_input_hw {cfg.yolo_input_hw} != frame rect {hw}")
    report = {"config": json.loads(json.dumps(cfg, default=lambda o: o.__dict__))}
    say(f"frames {frame_hw}, YOLO input {hw}, threads {a.threads}, val frames {len(val)}")

    # 1. export
    report["export_yolo"] = export_yolo(Path(a.yolo_run), out, hw, a.opset)
    tu = TorchBackend("unet", Path(a.unet_run) / "best.pt")
    t = time.time()
    report["export_unet"] = export_onnx("unet", tu, out / "unet.onnx", a.opset)
    say(f"U-Net export: {report['export_unet']['status']} in {time.time() - t:.0f}s")
    for k in ("export_yolo", "export_unet"):
        if report[k]["status"] != "ok":
            (rep / "deploy_report.json").write_text(json.dumps(report, indent=2, default=str))
            raise SystemExit(f"{k} failed: {report[k].get('error')}")
    for f in ("yolov8n.onnx", "unet.onnx"):
        report[f"{f}_mb"] = (out / f).stat().st_size / 2**20

    ty = YoloBackend(Path(a.yolo_run) / "train/weights/best.pt", 640, "cpu")
    torch.set_num_threads(a.threads)  # ultralytics changes it
    oy = YoloOnnx(out / "yolov8n.onnx", hw, threads=a.threads)
    ou = OnnxBackend("unet", out / "unet.onnx", tu.input_size)
    ou.sess = ort_session(out / "unet.onnx", a.threads)

    # 2. parity: every defect frame first (capped), then seeded normal frames
    rng = np.random.default_rng(42)
    d = val[val["binary_label"] == 1]
    n = val[val["binary_label"] == 0]
    half = a.parity_frames // 2
    pick = pd.concat(
        [
            d.iloc[rng.permutation(len(d))[:half]],
            n.iloc[rng.permutation(len(n))[: a.parity_frames - min(half, len(d))]],
        ]
    )
    frames = [store.sample(r)[0] for _, r in pick.iterrows()]
    t = time.time()
    report["parity_yolo"] = yolo_parity(ty, oy, frames, cfg.yolo_threshold)
    say(f"YOLO parity {report['parity_yolo']} ({time.time() - t:.0f}s)")
    t = time.time()
    report["parity_unet_map"] = parity(tu, ou, frames[:50])
    report["parity_unet_mask"] = unet_region_parity(tu, ou, frames[:50], cfg.unet_pixel_threshold)
    say(
        f"U-Net parity {report['parity_unet_map']} {report['parity_unet_mask']} "
        f"({time.time() - t:.0f}s)"
    )

    # 3. speed (CPU, batch 1, model + pre/post-processing, no decode)
    bf = frames[: a.bench_frames]
    pu_t = Predictor(tu, "unet", Thresholds(None, cfg.unet_pixel_threshold))
    pu_o = Predictor(ou, "unet", Thresholds(None, cfg.unet_pixel_threshold))
    speed = {}
    for name, fn, timed in [
        ("yolov8n_onnx", oy, len(bf)),
        ("yolov8n_pytorch", ty, len(bf)),
        ("unet_onnx", pu_o.predict, min(len(bf), 100)),
        ("unet_pytorch", pu_t.predict, min(len(bf), 100)),
    ]:
        t = time.time()
        r = benchmark(fn, bf, warmup=10, timed=timed)
        r.pop("environment", None)
        speed[name] = r
        say(
            f"speed {name}: p50 {r['p50_ms']:.1f} ms, p95 {r['p95_ms']:.1f} ms "
            f"({time.time() - t:.0f}s)"
        )
    report["speed_cpu"] = speed

    # 4. whole-validation replay through the ONNX pipeline
    if not a.skip_replay:
        gt = ground_truth_events(val, store)
        pipe = InspectionPipeline(oy, ou, cfg)
        t = time.time()
        report["val_replay"] = score_replay(replay_pipeline(pipe, val, store, 500), gt, val)
        say(f"val replay {report['val_replay']} ({(time.time() - t) / 60:.1f} min)")
    from visioninspect.mlops.provenance import environment

    report["environment"] = environment()
    (rep / "deploy_report.json").write_text(json.dumps(report, indent=2, default=str))
    say(f"wrote {rep / 'deploy_report.json'}")


if __name__ == "__main__":
    main()
