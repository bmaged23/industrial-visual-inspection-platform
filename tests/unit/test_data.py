import io
import zipfile

import pandas as pd
import pytest

from visioninspect.data.archive import build_index, count_runs, parse_sequence_id
from visioninspect.data.split import allocate, assert_disjoint


def make_zip(drop_label=False):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        seq, codes = "T1_S148_I108_1", [1, 2, 4, 4, 1, 1, 7]
        for i in range(1, 8):
            z.writestr(f"TSfabrics/IMAGE/{seq}/{i:06d}.jpeg", bytes([i]))
        z.writestr(f"TSfabrics/ANNOTATION/{seq}/cutline/000002.png", b"c")
        for i in (3, 4, 6):  # 6 has a mask but label 1; 7 has a defect label but no mask
            z.writestr(f"TSfabrics/ANNOTATION/{seq}/defect/{i:06d}.png", b"d")
        rows = codes[:-1] if drop_label else codes
        body = "FileName,Label\n" + "".join(f"{i:06d}.png,{c}\n" for i, c in enumerate(rows, 1))
        z.writestr(f"TSfabrics/CSV/{seq}.csv", body)
    return zipfile.ZipFile(buf)


def test_index_labels_and_conflicts():
    df = build_index(make_zip())
    assert list(df["binary_label"]) == [0, 0, 1, 1, 0, 1, 1]  # cutline-only stays negative
    assert list(df.loc[df["label_conflict"], "frame_index"]) == [6, 7]
    assert count_runs(df) == 2


def test_missing_label_fails_loudly():
    with pytest.raises(ValueError, match="no label"):
        build_index(make_zip(drop_label=True))


def test_takes_share_a_group():
    a, b = parse_sequence_id("T1_S148_I108_1"), parse_sequence_id("T1_S148_I108_2")
    assert a["group_id"] == b["group_id"] == "T1_S148_I108"


def synthetic(groups, textures=None):
    rows, uid = [], 0
    for gid, (n, defects) in groups.items():
        for i in range(n):
            uid += 1
            bad = i % 10 == 0 and i // 10 < defects
            rows.append((f"{gid}_1", gid, i + 1, int(bad), 4 if bad else 1, f"{uid:08x}", 1))
    cols = ["sequence_id", "group_id", "frame_index", "binary_label", "label_code"]
    df = pd.DataFrame(rows, columns=[*cols, "image_crc32", "image_bytes"])
    return df.assign(texture=df["group_id"].map(textures or {}).fillna(1).astype(int))


def test_split_is_disjoint_and_deterministic():
    df = synthetic({"a": (500, 20), "b": (120, 8), "c": (130, 8), "d": (200, 0), "e": (50, 0)})
    frac = {"train": 0.7, "val": 0.15, "test": 0.15}
    m = allocate(df, frac, 5)
    assert m == allocate(df, frac, 5)
    df["split"] = df["group_id"].map(m)
    assert_disjoint(df)
    for s in ("val", "test"):
        assert count_runs(df[df["split"] == s]) >= 5


def test_impossible_split_raises():
    with pytest.raises(ValueError, match="no allocation"):
        allocate(synthetic({"a": (100, 5)}), {"train": 0.7, "val": 0.15, "test": 0.15}, 1)


def test_leak_is_detected():
    df = synthetic({"a": (10, 1)})
    df["split"] = ["train"] * 5 + ["test"] * 5
    with pytest.raises(AssertionError):
        assert_disjoint(df)


def test_every_texture_is_in_train():
    groups = {"a": (700, 20), "b": (120, 8), "c": (130, 8), "d": (60, 0), "e": (50, 0)}
    df = synthetic(groups, {"d": 2, "e": 2})
    m = allocate(df, {"train": 0.7, "val": 0.15, "test": 0.15}, 5)
    assert "train" in {m["d"], m["e"]}
