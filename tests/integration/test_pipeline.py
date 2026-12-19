"""End-to-end on synthetic data: train -> inference -> ONNX parity -> video -> API."""

import threading
import time

import cv2
import pytest

torch = pytest.importorskip("torch")

from visioninspect.data.frames import FrameStore  # noqa: E402
from visioninspect.inference.backends import Predictor, Thresholds, TorchBackend  # noqa: E402
from visioninspect.training.trainer import TrainConfig, train  # noqa: E402


@pytest.fixture(scope="module")
def unet_ckpt(synth, tmp_path_factory):
    archive, df = synth
    out = tmp_path_factory.mktemp("unet")
    cfg = TrainConfig(
        model="unet",
        input_size=(64, 64),
        epochs=1,
        patience=1,
        batch_size=8,
        lr=1e-3,
        pretrained=False,
        num_workers=0,
    )
    s = train(cfg, df, archive, out, log=lambda *_: None)
    assert (out / "best.pt").exists() and s["epochs_run"] == 1
    return out / "best.pt"


def test_resume_continues_training(synth, tmp_path):
    archive, df = synth
    cfg = TrainConfig(
        model="resnet18",
        input_size=(64, 64),
        epochs=1,
        patience=5,
        batch_size=16,
        lr=1e-3,
        pretrained=False,
        num_workers=0,
    )
    train(cfg, df, archive, tmp_path, log=lambda *_: None)
    cfg.epochs = 2
    s = train(cfg, df, archive, tmp_path, resume=True, log=lambda *_: None)
    assert s["epochs_run"] == 2 and len(s["history"]) == 2


def test_predictor_contract(synth, unet_ckpt):
    archive, df = synth
    p = Predictor(TorchBackend("unet", unet_ckpt), "unet-test", Thresholds(0.5, 0.5))
    img = FrameStore(archive).image(df.iloc[0]["image_path"])
    out = p.predict(img, "f0")
    assert out.pixel_map.shape == img.shape and out.score_is_probability
    assert out.image_label in (0, 1) and {"model", "total"} <= set(out.timing_ms)
    assert out.to_json()["pixel_map"]["shape"] == [64, 80]


def test_onnx_export_parity(synth, unet_ckpt, tmp_path):
    pytest.importorskip("onnxruntime")
    from visioninspect.inference.backends import OnnxBackend
    from visioninspect.inference.onnx_export import export_onnx, parity

    archive, df = synth
    tb = TorchBackend("unet", unet_ckpt)
    rec = export_onnx("unet", tb, tmp_path / "u.onnx")
    assert rec["status"] == "ok", rec.get("error")
    ob = OnnxBackend("unet", rec["path"], tb.input_size)
    st = FrameStore(archive)
    r = parity(tb, ob, [st.image(x) for x in df["image_path"].head(4)])
    assert r["max_map_abs_diff"] < 1e-3


def test_video_pipeline_writes_mp4_and_events(synth, unet_ckpt, tmp_path):
    from visioninspect.inference.video_replay import run, sequence_frames

    archive, df = synth
    p = Predictor(TorchBackend("unet", unet_ckpt), "unet-test", Thresholds(0.0, 0.5))
    seq = df["sequence_id"].iloc[0]
    stats, _ = run(
        sequence_frames(df, FrameStore(archive), seq),
        p,
        seq,
        tmp_path / "o.mp4",
        tmp_path / "e.jsonl",
    )
    assert stats["frames_processed"] == 40 and stats["frames_dropped"] == 0
    cap = cv2.VideoCapture(str(tmp_path / "o.mp4"))
    assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 40


def test_api_endpoints(synth, unet_ckpt):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from visioninspect.serving.app import create_app

    c = TestClient(create_app(load_from_env=False))
    assert c.get("/health").json() == {"status": "ok"}
    assert c.get("/ready").status_code == 503
    assert c.post("/predict", files={"file": ("a.png", b"x", "image/png")}).status_code == 503
    archive, df = synth
    p = Predictor(TorchBackend("unet", unet_ckpt), "unet-test", Thresholds(0.0, 0.5))
    c = TestClient(create_app(p))
    assert c.get("/ready").json()["ready"] is True
    assert c.get("/version").json()["model_version"] == "unet-test"
    img = FrameStore(archive).image(df.iloc[0]["image_path"])
    png = cv2.imencode(".png", img)[1].tobytes()
    r = c.post("/predict", files={"file": ("a.png", png, "image/png")})
    assert r.status_code == 200 and r.json()["model_version"] == "unet-test"
    assert c.post("/predict", files={"file": ("a.txt", b"x", "text/plain")}).status_code == 415
    bad = c.post("/predict", files={"file": ("a.png", b"notanimage", "image/png")})
    assert bad.status_code == 400
    assert c.get("/events").status_code == 200
    assert c.get("/events?limit=0").status_code == 422
    assert "vi_requests_total" in c.get("/metrics").text


def test_worker_backpressure_and_degraded_state():
    from visioninspect.serving.worker import FrameWorker

    gate = threading.Event()
    w = FrameWorker(lambda item: gate.wait(), maxsize=2).start()
    accepted = [w.submit(i) for i in range(10)]
    assert sum(accepted) <= 3 and w.state.dropped >= 7  # bounded, counted, never silent
    gate.set()

    def boom(_):
        raise RuntimeError("model crashed")

    w2 = FrameWorker(boom, error_limit=2).start()
    w2.submit(1)
    w2.submit(2)
    time.sleep(0.6)
    assert w2.state.status == "degraded" and "crashed" in w2.state.reason
    w2.handle = lambda _: None
    w2.submit(3)
    time.sleep(0.6)
    assert w2.state.status == "ok"
    w.stop()
    w2.stop()


def test_stream_eval_writes_event_and_robustness(synth, unet_ckpt, tmp_path):
    import importlib.util
    import json
    import shutil

    import pandas as pd
    import yaml

    archive, df = synth
    spec = importlib.util.spec_from_file_location("stream_eval", "scripts/stream_eval.py")
    se = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(se)
    run = tmp_path / "unet"
    run.mkdir()
    shutil.copy(unet_ckpt, run / "best.pt")
    df = df.copy()
    df["split"] = "val"  # synthetic set: score every sequence
    man = tmp_path / "manifest.parquet"
    df.to_parquet(man)
    thr = tmp_path / "thresholds.yaml"
    thr.write_text(yaml.safe_dump({"models": {"unet": {"image": 0.0}}}))
    se.main(
        [
            "--model",
            "unet",
            "--run",
            str(run),
            "--data",
            str(archive),
            "--manifest",
            str(man),
            "--thresholds",
            str(thr),
            "--calibrate-pixel",
            "--calibration-normals",
            "8",
            "--corruptions",
            "brightness_dark:moderate,motion_blur:mild",
        ]
    )
    em = json.loads((run / "event_metrics.json").read_text())
    assert {"event_recall", "event_precision", "false_events_per_minute"} <= set(em)
    assert em["events_true"] > 0
    rob = pd.read_csv(run / "robustness.csv")
    assert list(rob["condition"]) == ["clean", "brightness_dark:moderate", "motion_blur:mild"]
    assert "gate_event_recall" in rob.columns
    t = yaml.safe_load(thr.read_text())["models"]["unet"]
    assert t["image"] == 0.0 and "pixel" in t


def test_stream_eval_test_split_uses_frozen_thresholds(synth, unet_ckpt, tmp_path):
    import importlib.util
    import json
    import shutil

    import pandas as pd
    import pytest
    import yaml

    archive, df = synth
    spec = importlib.util.spec_from_file_location("stream_eval", "scripts/stream_eval.py")
    se = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(se)
    run = tmp_path / "unet"
    run.mkdir()
    shutil.copy(unet_ckpt, run / "best.pt")
    df = df.copy()
    seqs = sorted(df["sequence_id"].unique())
    df["split"] = ["test" if s in seqs[: len(seqs) // 2 or 1] else "val" for s in df["sequence_id"]]
    man = tmp_path / "manifest.parquet"
    df.to_parquet(man)
    thr = tmp_path / "thresholds.yaml"
    frozen = {"models": {"unet": {"image": 0.0, "pixel": 0.5}}}
    thr.write_text(yaml.safe_dump(frozen))
    base = ["--model", "unet", "--run", str(run), "--data", str(archive)]
    base += ["--manifest", str(man), "--thresholds", str(thr), "--split", "test"]
    with pytest.raises(SystemExit):
        se.main([*base, "--calibrate-pixel"])
    se.main([*base, "--corruptions", "contrast:moderate"])
    assert yaml.safe_load(thr.read_text()) == frozen  # nothing re-calibrated on test
    m = json.loads((run / "test_metrics.json").read_text())
    assert m["split"] == "test" and m["image_threshold"] == 0.0 and m["pixel_threshold"] == 0.5
    assert m["frames"] == int((df["split"] == "test").sum())
    assert {"frame_auroc_ci95", "aupro_30", "recall_at_threshold"} <= set(m)
    rob = pd.read_csv(run / "test_robustness.csv")
    assert list(rob["condition"]) == ["clean", "contrast:moderate"]
    assert set(rob["split"]) == {"test"}
    assert not (run / "event_metrics.json").exists()
    assert len(pd.read_parquet(run / "test_scores.parquet")) == m["frames"]


def test_stream_eval_one_pass_matches_per_condition_replay(synth, unet_ckpt, tmp_path):
    import importlib.util
    import shutil

    import numpy as np

    from visioninspect.data.frames import FrameStore
    from visioninspect.evaluation.robustness import Corruption
    from visioninspect.inference.backends import Predictor, Thresholds, load_backend

    archive, df = synth
    spec = importlib.util.spec_from_file_location("stream_eval", "scripts/stream_eval.py")
    se = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(se)
    run = tmp_path / "unet"
    run.mkdir()
    shutil.copy(unet_ckpt, run / "best.pt")
    pred = Predictor(load_backend("unet", run), "unet", Thresholds(0.0, 0.5))
    conds = [None, Corruption("contrast", "moderate"), Corruption("motion_blur", "mild")]
    store = FrameStore(archive)
    multi = se.replay_multi(pred, df, archive, conds, (0.0, 1.0), workers=3, chunk=5)
    for c, (s, lab, acc, ev) in zip(conds, multi, strict=True):
        s0, lab0, acc0, ev0 = se.replay(pred, df, store, c, (0.0, 1.0))
        assert np.array_equal(s, s0) and np.array_equal(lab, lab0)
        assert np.array_equal(acc.normal, acc0.normal) and np.array_equal(acc.region, acc0.region)
        key = lambda es: [(e.sequence_id, sorted(e.frame_boxes.items())) for e in es]  # noqa: E731
        assert key(ev) == key(ev0)


def test_stream_eval_frame_shards_match_one_job(synth, unet_ckpt, tmp_path):
    import importlib.util
    import json
    import shutil

    import yaml

    archive, df = synth
    spec = importlib.util.spec_from_file_location("stream_eval", "scripts/stream_eval.py")
    se = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(se)
    df = df.copy()
    seqs = sorted(df["sequence_id"].unique())
    df["split"] = ["test" if s in seqs[: len(seqs) // 2 or 1] else "val" for s in df["sequence_id"]]
    man = tmp_path / "manifest.parquet"
    df.to_parquet(man)
    runs = {}
    for name in ("one", "sharded"):
        run = tmp_path / name
        run.mkdir()
        shutil.copy(unet_ckpt, run / "best.pt")
        thr = tmp_path / f"thr_{name}.yaml"
        thr.write_text(
            yaml.safe_dump(
                {"models": {"unet": {"image": 0.0, "pixel": 0.5, "aupro_range": [0, 1]}}}
            )
        )
        runs[name] = (run, thr)
    base = lambda run, thr: [  # noqa: E731
        *("--model", "unet", "--run", str(run), "--data", str(archive)),
        *("--manifest", str(man), "--thresholds", str(thr), "--split", "test"),
    ]
    for cond in ("clean", "contrast:moderate"):
        se.main([*base(*runs["one"]), "--only", cond])
        for i in range(3):
            se.main([*base(*runs["sharded"]), "--only", cond, "--frame-shard", f"{i}/3"])
    se.main(
        [*base(*runs["sharded"]), "--only", "clean,contrast:moderate", "--merge-frame-shards", "3"]
    )
    for f in ("test_clean.json", "test_contrast_moderate.json"):
        a = json.loads((runs["one"][0] / "conditions" / f).read_text())
        b = json.loads((runs["sharded"][0] / "conditions" / f).read_text())
        a.pop("wall_s"), b.pop("wall_s")
        assert a == b
    a = json.loads((runs["one"][0] / "test_metrics.json").read_text())
    b = json.loads((runs["sharded"][0] / "test_metrics.json").read_text())
    assert a == b


def test_threshold_sweep_on_validation(synth, unet_ckpt, tmp_path):
    import importlib.util
    import json
    import shutil

    import pandas as pd

    archive, df = synth
    spec = importlib.util.spec_from_file_location("threshold_sweep", "scripts/threshold_sweep.py")
    ts = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ts)
    df = df.copy()
    df["split"] = "val"
    man = tmp_path / "manifest.parquet"
    df.to_parquet(man)
    run = tmp_path / "unet"
    run.mkdir()
    shutil.copy(unet_ckpt, run / "best.pt")
    out = tmp_path / "out"
    base = ["--data", str(archive), "--manifest", str(man), "--out", str(out)]
    ts.main(["--phase", "score", "--model", "unet", "--run", str(run), *base])
    u = json.loads((out / "sweep_unet.json").read_text())
    # stand-in detector: boxes from U-Net regions at the 0.5 pixel threshold
    y = {"model": "yolov8n", "frames": []}
    for f in u["frames"]:
        bs = [
            [x, yy, x + w, yy + h, min(f["score"], 1.0)]
            for x, yy, w, h, _, _ in f["regions"]["0.5"]
        ]
        y["frames"].append({**{k: f[k] for k in ("seq", "fi", "y", "score")}, "boxes": bs})
    (out / "sweep_yolov8n.json").write_text(json.dumps(y))
    ts.main(
        [
            "--phase",
            "sweep",
            "--yolo",
            str(out / "sweep_yolov8n.json"),
            "--unet",
            str(out / "sweep_unet.json"),
            *base,
        ]
    )
    sw = pd.read_csv(out / "threshold_sweep.csv")
    assert set(sw["pipeline"]) == {"yolo", "yolo+unet", "unet"}
    assert sw["event_recall"].between(0, 1).all()
    picks = pd.read_csv(out / "threshold_picks.csv")
    assert len(picks) == 3 * len(ts.BUDGETS)
    assert (out / "thresholds_deploy.yaml").exists()
    ts.main(
        [
            "--phase",
            "sweep",
            "--tracker-grid",
            "--yolo",
            str(out / "sweep_yolov8n.json"),
            "--unet",
            str(out / "sweep_unet.json"),
            *base,
        ]
    )
    spec2 = importlib.util.spec_from_file_location("miss_analysis", "scripts/miss_analysis.py")
    ma = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(ma)
    ma.main(
        [
            "--yolo",
            str(out / "sweep_yolov8n.json"),
            "--unet",
            str(out / "sweep_unet.json"),
            "--data",
            str(archive),
            "--manifest",
            str(man),
            "--out",
            str(out),
        ]
    )
    det = pd.read_csv(out / "val_events_detail.csv")
    assert {"type", "yolo_max", "caught"} <= set(det.columns)
    assert len(pd.read_csv(out / "recall_options.csv")) > 10
    tr = pd.read_csv(out / "tracker_sweep.csv")
    assert set(tr["pipeline"]) == {"yolo", "yolo+unet"}
    assert len(set(tr["confirm_window"])) > 1
    assert len(pd.read_csv(out / "tracker_picks.csv")) == 2 * len(ts.BUDGETS)


class _FakeScreen:
    """Stand-in YOLOv8n: a fixed box on chosen frames, scored conf."""

    name = "fake"

    def __init__(self, hits, conf=0.7):
        self.hits, self.conf, self.i = set(hits), conf, -1

    def __call__(self, gray):
        self.i += 1
        if self.i in self.hits:
            return self.conf, None, [((10.0, 10.0, 14.0, 14.0), self.conf)]
        return 0.0, None, []


def test_deploy_config_matches_recommended_setting():
    from visioninspect.inference.pipeline import DeployConfig

    cfg = DeployConfig.from_yaml("configs/deploy.yaml")
    assert cfg.yolo_threshold == 0.60 and cfg.yolo_input_hw == (512, 640)
    t = cfg.tracker
    assert (t.confirm_hits, t.confirm_window, t.max_gap, t.centroid_max_px) == (3, 10, 10, 200)


def test_deploy_pipeline_alarm_and_outlines(synth, unet_ckpt):
    from visioninspect.inference.pipeline import DeployConfig, InspectionPipeline

    archive, df = synth
    img = FrameStore(archive).image(df.iloc[0]["image_path"])
    cfg = DeployConfig(unet_min_region_px=1, unet_pixel_threshold=0.0)
    calls = []
    unet = TorchBackend("unet", unet_ckpt)
    pipe = InspectionPipeline(_FakeScreen({0, 4, 8}), unet, cfg)
    orig = pipe.outlines
    pipe.outlines = lambda g: calls.append(1) or orig(g)
    outs = [pipe.process(img, "s1") for _ in range(12)]
    assert [o["frame_index"] for o in outs] == list(range(12))
    assert [o["flagged"] for o in outs].count(True) == 3 and len(calls) == 3  # U-Net on flagged
    assert outs[4]["regions"] and "outline" in outs[4]["regions"][0]
    fired = [
        i for i, o in enumerate(outs) if any(a["type"] == "event_confirmed" for a in o["alerts"])
    ]
    assert fired == [8]  # 3 detections within 10 frames
    ev = pipe.close("s1")
    assert len(ev) == 1 and ev[0].confirmed and ev[0].hits == 3
    # the old 2-in-3 rule never confirms these scattered hits
    from visioninspect.postprocessing.event_tracker import TrackerConfig

    old = DeployConfig(run_unet=False, tracker=TrackerConfig())  # 2 hits in 3 frames, 80 px
    p2 = InspectionPipeline(_FakeScreen({0, 4, 8}), None, old)
    assert not any(p2.process(img, "s")["alerts"] for _ in range(12))


def test_yolo_onnx_matches_ultralytics(tmp_path):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    ul = pytest.importorskip("ultralytics")
    import shutil
    from pathlib import Path

    import numpy as np

    from visioninspect.inference.backends import YoloBackend
    from visioninspect.inference.pipeline import YoloOnnx, rect_shape

    if not Path("yolov8n.pt").exists():
        pytest.skip("pretrained yolov8n.pt not present")
    shutil.copy("yolov8n.pt", tmp_path / "y.pt")
    hw = rect_shape((640, 800))
    assert hw == (512, 640)
    f = ul.YOLO(str(tmp_path / "y.pt")).export(
        format="onnx", imgsz=list(hw), opset=17, simplify=False, dynamic=False
    )
    tb, ob = YoloBackend(tmp_path / "y.pt", 640, "cpu"), YoloOnnx(f, hw)
    rng = np.random.default_rng(0)
    for _ in range(2):
        g = (rng.random((640, 800)) * 40 + 100).astype(np.uint8)
        for _ in range(6):
            x, y = (int(v) for v in rng.integers(0, 560, 2))
            cv2.rectangle(g, (x, y), (x + 80, y + 60), int(rng.integers(0, 255)), -1)
        s1, _, b1 = tb(g)
        s2, _, b2 = ob(g)
        assert abs(s1 - s2) < 1e-4
        top1 = max(b1, key=lambda b: b[1])[0]
        top2 = max(b2, key=lambda b: b[1])[0]
        assert np.allclose(top1, top2, atol=0.05)


def test_api_inspect_endpoint(synth, unet_ckpt):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from visioninspect.inference.pipeline import DeployConfig, InspectionPipeline
    from visioninspect.serving.app import create_app

    archive, df = synth
    img = FrameStore(archive).image(df.iloc[0]["image_path"])
    png = cv2.imencode(".png", img)[1].tobytes()
    pipe = InspectionPipeline(_FakeScreen({0, 1, 2}, conf=0.9), None, DeployConfig(run_unet=False))
    c = TestClient(create_app(load_from_env=False, pipeline=pipe))
    assert c.get("/ready").json() == {"ready": True, "mode": "pipeline"}
    assert c.get("/version").json()["yolo_threshold"] == 0.60
    alerts = []
    for i in range(3):
        r = c.post(
            "/inspect",
            files={"file": ("f.png", png, "image/png")},
            data={"stream_id": "cam1", "frame_index": str(i)},
        )
        assert r.status_code == 200 and r.json()["flagged"]
        alerts += r.json()["alerts"]
    assert [a["type"] for a in alerts] == ["event_confirmed"]
    assert c.post("/streams/cam1/close").json()["events"][0]["confirmed"]
    assert "vi_events_confirmed_total 1.0" in c.get("/metrics").text
    assert c.get("/events").json()


def test_deploy_build_end_to_end(synth, unet_ckpt, tmp_path):
    """Export, parity, speed and validation replay on synthetic data (pretrained YOLO stand-in)."""
    pytest.importorskip("onnxruntime")
    pytest.importorskip("ultralytics")
    import importlib.util
    import json
    import shutil
    from pathlib import Path

    if not Path("yolov8n.pt").exists():
        pytest.skip("pretrained yolov8n.pt not present")
    archive, df = synth
    df = df.copy()
    df["split"] = "val"
    man = tmp_path / "m.parquet"
    df.to_parquet(man)
    yr, ur = tmp_path / "yolo", tmp_path / "unet"
    (yr / "train/weights").mkdir(parents=True)
    ur.mkdir()
    shutil.copy("yolov8n.pt", yr / "train/weights/best.pt")
    shutil.copy(unet_ckpt, ur / "best.pt")
    cfg = tmp_path / "d.yaml"
    cfg.write_text(Path("configs/deploy.yaml").read_text().replace("[640, 512]", "[64, 64]"))
    spec = importlib.util.spec_from_file_location("deploy_build", "scripts/deploy_build.py")
    db = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(db)
    rep = tmp_path / "rep"
    db.main(
        [
            "--yolo-run", str(yr), "--unet-run", str(ur), "--data", str(archive),
            "--manifest", str(man), "--deploy", str(cfg), "--out", str(tmp_path / "onnx"),
            "--reports", str(rep), "--threads", "2", "--parity-frames", "6",
            "--bench-frames", "4", "--max-frames", "60",
        ]
    )  # fmt: skip
    r = json.loads((rep / "deploy_report.json").read_text())
    assert r["export_yolo"]["status"] == "ok" and r["export_unet"]["status"] == "ok"
    assert r["parity_yolo"]["max_score_abs_diff"] < 1e-3
    assert r["parity_unet_map"]["max_map_abs_diff"] < 1e-3
    assert r["val_replay"]["frames"] == 60 and "yolov8n_onnx" in r["speed_cpu"]


def _tiny_yolo_onnx(path, hw):
    """Stand-in YOLOv8 ONNX head: one centred box whose confidence is the frame's mean
    brightness. Same input/output layout as the exported detector, (1, 5, N)."""

    class Head(torch.nn.Module):
        def forward(self, x):
            conf = x.mean(dim=(1, 2, 3)).reshape(1, 1, 1).expand(1, 1, 2)
            h, w = x.shape[2], x.shape[3]
            box = torch.tensor([[w / 2, w / 4], [h / 2, h / 4], [w / 4, 8.0], [h / 4, 8.0]])
            return torch.cat([box[None], conf], 1)

    torch.onnx.export(
        Head(), torch.zeros(1, 3, *hw), str(path), opset_version=17, dynamo=False,
        input_names=["images"], output_names=["output0"],
    )  # fmt: skip
    return path


def test_deploy_test_replay_and_video(synth, unet_ckpt, tmp_path):
    """Frozen-setting replay on the test split with event scoring and a demo MP4."""
    pytest.importorskip("onnxruntime")
    import importlib.util
    import json
    from pathlib import Path

    from visioninspect.inference.onnx_export import export_onnx

    archive, df = synth
    man = tmp_path / "m.parquet"
    df.to_parquet(man)
    hw = (64, 64)
    yolo = _tiny_yolo_onnx(tmp_path / "y.onnx", hw)
    unet = export_onnx("unet", TorchBackend("unet", unet_ckpt), tmp_path / "u.onnx")["path"]
    cfg = tmp_path / "d.yaml"
    cfg.write_text(
        Path("configs/deploy.yaml")
        .read_text()
        .replace("[640, 512]", "[64, 64]")
        .replace("[512, 640]", "[64, 64]")
        .replace("yolo_threshold: 0.60", "yolo_threshold: 0.0")
    )
    spec = importlib.util.spec_from_file_location("deploy_test", "scripts/deploy_test.py")
    dt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dt)
    rep = tmp_path / "rep"
    dt.main(
        [
            "--yolo", str(yolo), "--unet", str(unet), "--data", str(archive),
            "--manifest", str(man), "--deploy", str(cfg), "--reports", str(rep),
            "--videos", "1", "--video-scale", "1",
        ]
    )  # fmt: skip
    r = json.loads((rep / "test_replay.json").read_text())
    n = int((df["split"] == "test").sum())
    assert r["frames"] == n and r["frames_flagged"] == n  # threshold 0: every frame flagged
    assert r["events_true"] >= 1  # the fixed stand-in box overlaps defects in time, not space
    assert r["events_caught_time_overlap_only"] == r["events_true"]
    assert r["events"][0]["defect_type"] != "?"
    assert set(r["per_sequence"]) == set(df[df["split"] == "test"]["sequence_id"])
    v = r["videos"][0]
    cap = cv2.VideoCapture(str(rep / "video" / v["file"]))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == v["frames"]
