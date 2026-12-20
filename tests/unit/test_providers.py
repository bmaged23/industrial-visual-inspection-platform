import pytest


def test_gpu_providers_fall_back_to_cpu_without_a_device(monkeypatch):
    pytest.importorskip("fastapi")
    from visioninspect.serving import app as app_mod

    monkeypatch.setattr(app_mod, "cuda_device_count", lambda: 0)
    gpu = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert app_mod.usable_providers(gpu) == ["CPUExecutionProvider"]
    assert app_mod.usable_providers(["CUDAExecutionProvider"]) == ["CPUExecutionProvider"]
    monkeypatch.setattr(app_mod, "cuda_device_count", lambda: 1)
    assert app_mod.usable_providers(gpu) == gpu
