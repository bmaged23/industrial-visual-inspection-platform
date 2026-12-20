import numpy as np
import pytest

from visioninspect.mlops.drift import DriftMonitor, psi
from visioninspect.mlops.registry import Registry


def test_psi_zero_for_same_and_large_for_shift():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 5000)
    assert psi(a, rng.normal(0, 1, 5000)) < 0.02
    assert psi(a, rng.normal(1.5, 1, 5000)) > 0.2


def test_drift_needs_three_consecutive_windows():
    rng = np.random.default_rng(1)
    mon = DriftMonitor({"brightness": rng.normal(128, 5, 5000)}, window=200)
    recs = []
    for _ in range(3 * 200):
        r = mon.update({"brightness": rng.normal(160, 5)})
        if r:
            recs.append(r)
    assert [r["drift_alert"] for r in recs] == [False, False, True]
    assert recs[-1]["action"] == "human review required"


def test_registry_requires_gates_and_approval_and_rolls_back(tmp_path):
    reg = Registry(tmp_path / "r.json")
    rel = {"model_version": "v1", "artifact_sha256": "a", "image_digest": "sha256:1"}
    with pytest.raises(PermissionError):
        reg.promote(rel, gates_passed=False, approved_by="bola")
    with pytest.raises(PermissionError):
        reg.promote(rel, gates_passed=True, approved_by=None)
    reg.promote(rel, True, "bola")
    reg.promote({**rel, "model_version": "v2"}, True, "bola")
    assert Registry(tmp_path / "r.json").data["champion"]["model_version"] == "v2"
    assert reg.rollback("p95 regression")["model_version"] == "v1"
    with pytest.raises(LookupError):
        reg.rollback("again")


def test_dashboard_metric_parsing():
    pytest.importorskip("fastapi")
    from visioninspect.serving.dashboard import parse_metrics

    m = parse_metrics(
        '# HELP x\nvi_ready 1.0\nvi_requests_total{endpoint="predict",status="200"} 5.0\n'
    )
    assert m["vi_ready"] == 1.0 and m['vi_requests_total{endpoint="predict",status="200"}'] == 5
