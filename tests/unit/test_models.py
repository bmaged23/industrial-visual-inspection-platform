import numpy as np
import pytest

torch = pytest.importorskip("torch")

from torch.utils.data import DataLoader  # noqa: E402

from visioninspect.data.frames import FrameStore  # noqa: E402
from visioninspect.data.loaders import (  # noqa: E402
    AugmentConfig,
    FrameDataset,
    normal_only,
    positive_weight,
    stratified_normal_sample,
)
from visioninspect.models.anomaly import PaDiM, PatchCore, greedy_coreset, load_anomaly  # noqa: E402
from visioninspect.models.supervised import ResNetUNet, resnet18_classifier, unet_loss  # noqa: E402


def test_dataset_shapes_and_augment_determinism(synth):
    archive, df = synth
    ds = FrameDataset(df, FrameStore(archive), (64, 64), AugmentConfig(), seed=1)
    a, b = ds[3], ds[3]
    assert a["image"].shape == (3, 64, 64) and a["defect"].shape == (1, 64, 64)
    assert torch.equal(a["image"], b["image"])
    assert a["valid"].sum() == 64 * 51  # 80x64 letterboxed into 64x64
    ds.set_epoch(1)
    assert a["label"] == ds[3]["label"]


def test_normal_only_and_sampling(synth):
    _, df = synth
    n = normal_only(df)
    assert (n["split"] == "train").all() and not n["binary_label"].any()
    s = stratified_normal_sample(df, 20)
    assert 15 <= len(s) <= 30 and not s["binary_label"].any()
    assert s["cutline_mask_path"].notna().any()  # cutlines are kept, not omitted
    assert positive_weight([0, 0, 0, 1]) == 3.0


def test_supervised_forward_and_loss():
    x = torch.randn(2, 3, 64, 64)
    assert resnet18_classifier(False)(x).shape == (2, 1)
    net = ResNetUNet(False)
    y = net(x)
    assert y.shape == (2, 1, 64, 64)
    t = (torch.rand(2, 1, 64, 64) > 0.9).float()
    loss = unet_loss(y, t, 5.0, torch.ones_like(t, dtype=torch.bool))
    loss.backward()
    assert torch.isfinite(loss)


def test_coreset_covers_clusters():
    g = torch.Generator().manual_seed(0)
    centers = torch.tensor([[0.0, 0], [10, 0], [0, 10], [10, 10]])
    pts = torch.cat([c + 0.1 * torch.randn(50, 2, generator=g) for c in centers])
    idx = greedy_coreset(pts, 4 / 200)
    chosen = pts[idx]
    assert torch.cdist(centers, chosen).min(1).values.max() < 1.0


@pytest.mark.parametrize("cls", [PaDiM, PatchCore])
def test_anomaly_models_fit_score_and_reload(cls, synth, tmp_path):
    archive, df = synth
    ds = FrameDataset(normal_only(df), FrameStore(archive), (64, 64))
    kw = {"backbone": "resnet18", "layers": ("layer2", "layer3")} if cls is PatchCore else {}
    m = cls(pretrained=False, **kw)
    for b in DataLoader(ds, 16):
        m.partial_fit(b["image"])
    m.finalize()
    x = next(iter(DataLoader(ds, 4)))["image"]
    s, maps = m(x)
    assert s.shape == (4,) and maps.shape == (4, 64, 64)
    cfg = {"model": cls.__name__.lower(), **kw}
    torch.save({"state_dict": m.state_dict(), "config": cfg}, tmp_path / "m.pt")
    m2, _ = load_anomaly(tmp_path / "m.pt")
    s2, maps2 = m2(x)
    np.testing.assert_allclose(s2.numpy(), s.numpy(), rtol=1e-5)
