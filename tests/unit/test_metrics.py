import numpy as np
import pytest

from visioninspect.metrics.aupro import aupro, normalized_area, pro_curve
from visioninspect.metrics.selection import selection_score


def test_spec_toy_curve():
    assert normalized_area([0, 0.02, 0.05], [0.4, 0.8, 1.0], 0.05) == pytest.approx(0.78)


def test_interpolates_at_limit():
    assert normalized_area([0, 0.10], [0, 1.0], 0.05) == pytest.approx(0.25)


def test_perfect_and_inverted_maps():
    mask = np.zeros((40, 40), np.uint8)
    mask[5:10, 5:10] = 255
    assert aupro([mask / 255.0], [mask]) == pytest.approx(1.0)
    assert aupro([1 - mask / 255.0], [mask]) == pytest.approx(0.0, abs=1e-9)


def test_regions_weigh_equally_regardless_of_size():
    mask = np.zeros((50, 50), np.uint8)
    mask[0:20, 0:20] = 1  # large region, missed
    mask[40:42, 40:42] = 1  # small region, found
    score = np.zeros((50, 50))
    score[40:42, 40:42] = 1.0
    fpr, pro = pro_curve([score], [mask])
    assert fpr[1] == 0 and pro[1] == pytest.approx(0.5)


def test_constant_map_is_chance_level():
    mask = np.zeros((20, 20), np.uint8)
    mask[:4, :4] = 1
    assert aupro([np.ones((20, 20))], [mask], 0.05) == pytest.approx(0.025)


def test_padding_is_ignored():
    mask = np.zeros((20, 20), np.uint8)
    mask[5:8, 5:8] = 1
    score = mask.astype(float)
    valid = np.ones((20, 20), bool)
    valid[:, 15:] = False
    score[:, 15:] = 9.0
    assert aupro([score], [mask], valid=[valid]) == pytest.approx(1.0)
    assert aupro([score], [mask]) < 1.0


def test_needs_a_defect():
    with pytest.raises(ValueError):
        aupro([np.zeros((4, 4))], [np.zeros((4, 4))])


def test_selection_score_spec_example():
    assert selection_score(0.97, 0.92, 0.95, 65) == pytest.approx(0.954)
    assert selection_score(0.97, 0.92, 0.95, 30) == selection_score(0.97, 0.92, 0.95, 60)
    assert selection_score(0.9, None, 0.9, 60) is None
