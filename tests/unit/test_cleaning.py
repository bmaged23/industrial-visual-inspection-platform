import numpy as np
import pandas as pd

from visioninspect.data.cleaning import clean_defect_mask, relabel_conflicts


def _mask():
    return np.zeros((640, 800), bool)


def test_strip_removed_when_other_region_present():
    m = _mask()
    m[:, 100:120] = True  # full-height strip
    m[300:320, 500:530] = True  # real defect
    out = clean_defect_mask(m)
    assert not out[:, 100:120].any()
    assert out[300:320, 500:530].all()


def test_strip_only_mask_kept():
    m = _mask()
    m[:, 100:120] = True  # dropped stitch: the line is the defect
    assert (clean_defect_mask(m) == m).all()


def test_wide_or_short_regions_kept():
    m = _mask()
    m[:, 100:200] = True  # too wide for a strip
    m[0:300, 400:410] = True  # not full height
    assert (clean_defect_mask(m) == m).all()


def test_relabel_conflicts():
    df = pd.DataFrame(
        {
            "label_code": [1, 7, 1],
            "defect_mask_path": ["m.png", None, None],
            "label_conflict": [True, True, False],
            "binary_label": [1, 1, 0],
        }
    )
    out = relabel_conflicts(df)
    assert out["binary_label"].tolist() == [0, 1, 0]
    assert out["defect_mask_path"].isna().all()
    assert out["cleaned"].tolist() == [True, False, False]
