import numpy as np
import pytest

from visioninspect.postprocessing.localization import Letterbox, regions_from_mask, severity


def test_empty_and_full_masks():
    assert regions_from_mask(np.zeros((640, 800), np.uint8)) == []
    (r,) = regions_from_mask(np.ones((640, 800), np.uint8))
    assert r.area_percent == 100 and r.box == (0, 0, 800, 640) and r.severity == "critical"


def test_overlapping_masks_count_once():
    a, b = np.zeros((2, 100, 100), np.uint8)
    a[10:20, 10:20] = 1
    b[15:25, 15:25] = 1
    (r,) = regions_from_mask(a | b)
    assert r.area_px == 175


def test_multiple_components():
    m = np.zeros((200, 200), np.uint8)
    m[0:2, 0:2] = 1
    m[50:70, 50:70] = 1
    rs = regions_from_mask(m)
    assert sorted(r.area_px for r in rs) == [4, 400]
    assert sorted(r.severity for r in rs) == ["critical", "low"]


@pytest.mark.parametrize(
    ("pct", "want"),
    [(None, "unknown"), (0, "none"), (0.0999, "low"), (0.1, "medium"), (0.5, "critical")],
)
def test_severity_bins(pct, want):
    assert severity(pct) == want


@pytest.mark.parametrize("dst", [(320, 256), (256, 256), (640, 640), (640, 512)])
def test_letterbox_roundtrip(dst):
    lb = Letterbox((800, 640), dst)
    box = (13.0, 600.0, 790.0, 639.0)
    assert lb.box_to_src(lb.box_to_dst(box)) == pytest.approx(box)
    img = np.full((640, 800), 200, np.uint8)
    out = lb.apply(img)
    assert out.shape == (dst[1], dst[0])
    assert lb.invert_map(out.astype(np.float32)) == pytest.approx(200)
