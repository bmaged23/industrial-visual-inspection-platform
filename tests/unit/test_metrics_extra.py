import numpy as np
import pytest

from visioninspect.metrics.aupro import AUPROAccumulator, aupro
from visioninspect.metrics.overlap import box_iou, mask_dice, mask_iou
from visioninspect.metrics.ranking import auroc, average_precision, prf, threshold_for_recall


def noisy_maps(seed=0, n=6):
    rng = np.random.default_rng(seed)
    scores, masks = [], []
    for i in range(n):
        m = np.zeros((32, 40), np.uint8)
        if i % 2 == 0:
            m[5:10, 5:12] = 1
            m[20:22, 30:38] = 1
        scores.append(m * 0.6 + rng.normal(0, 0.3, m.shape))
        masks.append(m)
    return scores, masks


def test_streaming_aupro_matches_exact():
    s, m = noisy_maps()
    exact = aupro(s, m)
    acc = AUPROAccumulator(min(x.min() for x in s), max(x.max() for x in s), 20000)
    for a, b in zip(s, m, strict=True):
        acc.update(a, b)
    assert 0.05 < exact < 0.95
    assert acc.compute() == pytest.approx(exact, abs=0.01)


def test_auroc_ap_known_values():
    y = [0, 0, 1, 1]
    s = [0.1, 0.4, 0.35, 0.8]
    assert auroc(y, s) == pytest.approx(0.75)  # sklearn reference value
    assert average_precision(y, s) == pytest.approx(0.8333333)  # sklearn reference value
    assert auroc([1, 1], [0.1, 0.2]) is None
    assert auroc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5)


def test_prf_and_threshold():
    m = prf(8, 2, 2, 88)
    assert m["recall"] == m["precision"] == 0.8 and m["fpr"] == pytest.approx(2 / 90)
    assert prf(0, 0, 0)["recall"] is None
    y = np.array([0, 0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.6, 0.5, 0.9])
    assert threshold_for_recall(y, s, 1.0) == 0.5
    assert threshold_for_recall(y, s, 0.5) == 0.9


def test_overlap():
    a = np.zeros((10, 10), bool)
    a[0:4, 0:4] = True
    b = np.zeros((10, 10), bool)
    b[2:6, 0:4] = True
    assert mask_iou(a, b) == pytest.approx(8 / 24)
    assert mask_dice(a, b) == pytest.approx(0.5)
    assert mask_iou(np.zeros((2, 2)), np.zeros((2, 2))) == 1.0
    assert box_iou([[0, 0, 4, 4]], [[0, 2, 4, 6]])[0, 0] == pytest.approx(8 / 24)
    assert box_iou([[0, 0, 1, 1]], [[5, 5, 6, 6]])[0, 0] == 0
