import numpy as np
import pandas as pd
import pytest
import yaml

from visioninspect.evaluation.bootstrap import group_bootstrap, paired_difference
from visioninspect.evaluation.events import (
    candidate_gt_events,
    false_events_per_minute,
    match_events,
)
from visioninspect.evaluation.leaderboard import rank, top_candidates
from visioninspect.evaluation.robustness import (
    Corruption,
    all_conditions,
    degradation_pp,
    moderate_gates,
)
from visioninspect.postprocessing.event_tracker import (
    AlertSink,
    Detection,
    EventTracker,
    TrackerConfig,
)
from visioninspect.postprocessing.regions import (
    PostprocessConfig,
    box_only,
    localize,
    no_localization,
)
from visioninspect.training.calibration import freeze, image_threshold, load, pixel_threshold


def test_localize_threshold_morphology_and_area():
    m = np.zeros((100, 100), np.float32)
    m[10:20, 10:20] = 1.0  # 1% -> critical
    m[50, 50] = 1.0  # single pixel noise
    loc = localize(m, PostprocessConfig(0.5, min_region_px=2))
    assert len(loc.regions) == 1 and loc.total_area_px == 100
    assert loc.total_area_percent == pytest.approx(1.0) and loc.severity == "critical"
    assert localize(np.zeros((10, 10)), PostprocessConfig(0.5)).severity == "none"
    full = localize(np.ones((10, 10)), PostprocessConfig(0.5))
    assert full.total_area_percent == pytest.approx(100)


def test_box_only_is_estimate_and_resnet_unknown():
    b = box_only([[0, 0, 10, 10]], (100, 100))
    assert b.basis == "box_estimate" and b.severity == "critical_estimate"
    assert no_localization().severity == "unknown"


def _det(f, x, sev="low", score=0.9):
    return Detection(f, (x, 10, x + 10, 20), score, sev, 0.05)


def test_tracker_confirms_once_and_escalates(tmp_path):
    sink = AlertSink(tmp_path / "a.jsonl", tmp_path / "a.db")
    tr = EventTracker("seq", "v1", "pytorch", TrackerConfig(fast_critical=False), sink)
    alerts = []
    for f in range(5):  # moving defect, 3 px per frame
        sev = "critical" if f == 3 else "low"
        alerts += tr.update(f, [_det(f, 10 + 3 * f, sev)])
    for f in range(5, 10):
        tr.update(f, [])
    ev = tr.close()
    kinds = [a["type"] for a in alerts]
    assert kinds.count("event_confirmed") == 1 and kinds.count("severity_escalated") == 1
    assert len(tr.confirmed_events) == 1 and ev[0].severity == "critical"
    assert sink.history(severity="critical")
    assert (tmp_path / "a.jsonl").read_text().count("\n") >= 3


def test_single_frame_noise_is_provisional_but_critical_is_fast():
    tr = EventTracker("s", "v", "b", TrackerConfig(fast_critical=False))
    tr.update(0, [_det(0, 10)])
    for f in range(1, 6):
        tr.update(f, [])
    tr.close()
    assert tr.confirmed_events == [] and len(tr.finished) == 1
    tr = EventTracker("s", "v", "b", TrackerConfig(fast_critical=True))
    assert tr.update(0, [_det(0, 10, "critical")])[0]["type"] == "event_confirmed"


def test_two_simultaneous_defects_stay_separate():
    tr = EventTracker("s", "v", "b")
    for f in range(4):
        tr.update(f, [_det(f, 10 + f), _det(f, 400 + f)])
    tr.close()
    assert len(tr.confirmed_events) == 2


def test_event_matching_one_to_one():
    gt = [
        {"sequence_id": "s", "frame_boxes": {1: (0, 0, 10, 10), 2: (0, 2, 10, 12)}},
        {"sequence_id": "s", "frame_boxes": {9: (50, 50, 60, 60)}},
    ]
    pred = [
        {"sequence_id": "s", "frame_boxes": {2: (0, 2, 10, 12)}},
        {"sequence_id": "s", "frame_boxes": {2: (1, 2, 11, 12)}},  # duplicate of same GT
        {"sequence_id": "s", "frame_boxes": {20: (0, 0, 5, 5)}},
    ]
    r = match_events(pred, gt)
    assert (r["tp"], r["fp"], r["fn"]) == (1, 2, 1)
    assert false_events_per_minute(2, 1800)["false_events_per_minute"] == pytest.approx(2.0)


def test_candidate_gt_events_from_labels_only():
    df = pd.DataFrame(
        {"sequence_id": ["a"] * 6, "frame_index": range(6), "binary_label": [0, 1, 1, 0, 1, 0]}
    )
    ev = candidate_gt_events(df)
    assert [(e["start_frame"], e["end_frame"]) for e in ev] == [(1, 2), (4, 4)]


def test_group_bootstrap_ci_contains_point():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {"sequence_id": np.repeat(list("abcdefgh"), 50), "label": rng.integers(0, 2, 400)}
    )
    df["score"] = df["label"] + rng.normal(0, 1, 400)
    from visioninspect.metrics.ranking import auroc

    ci = group_bootstrap(df, lambda x: auroc(x["label"], x["score"]), n=200)
    assert ci["low"] <= ci["point"] <= ci["high"] and ci["effective_groups"] == 8
    d = paired_difference(df, df, lambda x: auroc(x["label"], x["score"]), n=50)
    assert d["point"] == 0 and d["low"] == d["high"] == 0


GATES = yaml.safe_load(open("configs/gates.yaml"))


def test_leaderboard_ranks_only_eligible_and_tiebreaks():
    rows = [
        {"model": "resnet18", "event_recall": 0.99, "event_precision": 0.99, "aupro_5": None},
        {
            "model": "padim",
            "event_recall": 0.96,
            "event_precision": 0.95,
            "aupro_5": 0.9,
            "fps": 40,
            "false_events_per_minute": 0.1,
        },
        {
            "model": "unet",
            "event_recall": 0.97,
            "event_precision": 0.92,
            "aupro_5": 0.88,
            "fps": 30,
            "false_events_per_minute": 0.5,
        },
        {
            "model": "patchcore",
            "event_recall": 0.80,
            "event_precision": 0.9,
            "aupro_5": 0.95,
            "fps": 10,
            "false_events_per_minute": 2,
        },
    ]
    b = rank(rows, GATES)
    assert b.iloc[-1]["model"] == "resnet18" and pd.isna(b.iloc[-1]["score"])
    top = top_candidates(b)
    assert list(top["model"])[:2] == ["padim", "unet"]
    assert top.set_index("model").loc["patchcore", "status"] == "research_candidate"


def test_corruptions_deterministic_and_geometry_preserving():
    img = (np.random.default_rng(0).random((64, 80)) * 255).astype(np.uint8)
    for c in all_conditions():
        a = c.apply(img, "seqA", 3)
        assert a.shape == img.shape and a.dtype == np.uint8
        assert np.array_equal(a, c.apply(img, "seqA", 3))
    n = Corruption("gaussian_noise", "moderate")
    assert not np.array_equal(n.apply(img, "s", 1), n.apply(img, "s", 2))
    b = Corruption("motion_blur", "moderate")
    assert b.blur_angle("s") == b.blur_angle("s")
    assert (
        Corruption("brightness_dark", "severe").apply(np.full((2, 2), 200, np.uint8))[0, 0] == 100
    )
    assert degradation_pp(0.98, 0.94) == pytest.approx(4.0)
    g = moderate_gates(
        {"event_recall": 0.98, "aupro_5": 0.9}, {"event_recall": 0.94, "aupro_5": 0.85}, GATES
    )
    assert g["event_recall"] and g["recall_drop"] and g["aupro_drop"]


def test_calibration_and_serialisation(tmp_path):
    y = np.array([0, 0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.6, 0.5, 0.9])
    r = image_threshold(y, s, 1.0)
    assert r["image"] == 0.5 and r["val_recall"] == 1.0
    p = tmp_path / "t.yaml"
    freeze(p, "padim", r, "val_scores.parquet")
    assert load(p, "padim")["image"] == 0.5 and load(p, "padim")["calibrated_on"] == "validation"
    m = np.zeros((20, 20))
    m[5:10, 5:10] = 1
    maps = [m + 0.01 * np.random.default_rng(1).random((20, 20)), np.zeros((20, 20))]
    masks = [m.astype(bool), np.zeros((20, 20), bool)]
    pt = pixel_threshold(maps, masks, max_normal_fpr=0.01)
    assert pt["status"] == "ok" and pt["val_dice"] > 0.95
