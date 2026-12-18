"""End-to-end on synthetic data: train -> inference -> ONNX parity -> video -> API."""

import threading
import time

import cv2
import pytest

torch = pytest.importorskip("torch")

from visioninspect.data.frames import FrameStore  # noqa: E402
from visioninspect.inference import Predictor, Thresholds, TorchBackend  # noqa: E402
from visioninspect.training import TrainConfig, train  # noqa: E402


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
    from visioninspect.export import export_onnx, parity
    from visioninspect.inference import OnnxBackend

    archive, df = synth
    tb = TorchBackend("unet", unet_ckpt)
    rec = export_onnx("unet", tb, tmp_path / "u.onnx")
    assert rec["status"] == "ok", rec.get("error")
    ob = OnnxBackend("unet", rec["path"], tb.input_size)
    st = FrameStore(archive)
    r = parity(tb, ob, [st.image(x) for x in df["image_path"].head(4)])
    assert r["max_map_abs_diff"] < 1e-3


def test_video_pipeline_writes_mp4_and_events(synth, unet_ckpt, tmp_path):
    from visioninspect.video import run, sequence_frames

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

    from visioninspect.api.app import create_app

    c = TestClient(create_app(load_from_env=False))
    assert c.get("/health").json() == {"status": "ok"}
    assert c.get("/ready").status_code == 503
    assert c.post("/predict", files={"file": ("a.png", b"x", "image/png")}).status_code == 503
    archive, df = synth
    p = Predictor(TorchBackend("unet", unet_ckpt), "unet-test", Thresholds(0.0, 0.5))
    c = TestClient(create_app(p))
    assert c.get("/ready").json() == {"ready": True}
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
    from visioninspect.api.worker import FrameWorker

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
    from visioninspect.inference import Predictor, Thresholds, load_backend
    from visioninspect.robustness import Corruption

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
    tr = pd.read_csv(out / "tracker_sweep.csv")
    assert set(tr["pipeline"]) == {"yolo", "yolo+unet"}
    assert len(set(tr["confirm_window"])) > 1
    assert len(pd.read_csv(out / "tracker_picks.csv")) == 2 * len(ts.BUDGETS)
