import numpy as np

from visioninspect.data.frames import FrameStore
from visioninspect.postprocessing.localization import Letterbox, yolo_labels


def test_synthetic_archive_indexes_like_tsfabrics(synth):
    archive, df = synth
    assert df["sequence_id"].nunique() == 6
    assert df["binary_label"].sum() > 0
    assert set(df["split"]) == {"train", "val", "test"}
    # cutline-only frames are negative
    cut_only = df[df["cutline_mask_path"].notna() & df["defect_mask_path"].isna()]
    assert len(cut_only) and not cut_only["binary_label"].any()


def test_frame_store_reads_masks(synth):
    archive, df = synth
    st = FrameStore(archive)
    row = df[df["binary_label"] == 1].iloc[0]
    img, d, c = st.sample(row)
    assert img.dtype == np.uint8 and img.shape == (64, 80)
    assert d.any() and d.dtype == bool
    row = df[df["binary_label"] == 0].iloc[0]
    assert not st.sample(row)[1].any()


def test_letterbox_valid_mask_and_yolo():
    lb = Letterbox((800, 640), (256, 256))
    v = lb.valid_mask()
    assert v.shape == (256, 256) and v.sum() == 256 * 205 and not v[0].any()
    m = np.zeros((64, 80), bool)
    m[10:20, 40:60] = True
    assert yolo_labels(m) == [(0, 50 / 80, 15 / 64, 20 / 80, 10 / 64)]
