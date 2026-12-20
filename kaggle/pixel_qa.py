"""M1.1 pixel checks on the local archive: decode every frame and cutline mask, and render
review sheets for the human checks the spec asks for (30 frames, suspected cutline strips).

python kaggle/pixel_qa.py TSfabrics.zip   (run from the repository root)
"""

from __future__ import annotations

import json
import sys
import zipfile
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ARCHIVE = None
_ZIP = None


def _init(path):
    global _ZIP
    _ZIP = zipfile.ZipFile(path)


def _check(item):
    kind, rel = item
    try:
        img = cv2.imdecode(np.frombuffer(_ZIP.read(rel), np.uint8), cv2.IMREAD_UNCHANGED)
    except Exception as e:  # noqa: BLE001
        return kind, rel, "error", str(e)
    if img is None:
        return kind, rel, "undecodable", None
    return kind, rel, "ok", list(img.shape)


def _gray(z, rel):
    return cv2.imdecode(np.frombuffer(z.read(rel), np.uint8), cv2.IMREAD_GRAYSCALE)


def _tile(z, row, w=320):
    img = cv2.cvtColor(_gray(z, row.image_path), cv2.COLOR_GRAY2BGR)
    for col, rel in (((0, 0, 255), row.defect_mask_path), ((255, 128, 0), row.cutline_mask_path)):
        if isinstance(rel, str):
            m = _gray(z, rel) >= 128
            cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, 2)
            cv2.drawContours(img, cnts, -1, col, 3)
    img = cv2.resize(img, (w, int(w * img.shape[0] / img.shape[1])))
    cv2.putText(
        img,
        f"{row.sequence_id} #{row.frame_index} {row.label_name}",
        (4, 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (0, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return img


def sheet(z, rows, path, cols=6):
    tiles = [_tile(z, r) for r in rows.itertuples()]
    if not tiles:
        return
    blank = np.zeros_like(tiles[0])
    tiles += [blank] * (-len(tiles) % cols)
    grid = np.vstack([np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)])
    cv2.imwrite(str(path), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    archive = sys.argv[1]
    out = Path("reports/data_qa")
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet("data/index.parquet")
    items = [("image", p) for p in df["image_path"]]
    items += [("cutline_mask", p) for p in df["cutline_mask_path"].dropna()]
    items += [("defect_mask", p) for p in df["defect_mask_path"].dropna()]
    with Pool(None, _init, (archive,)) as pool:
        res = pool.map(_check, items, chunksize=256)
    bad = [r for r in res if r[2] != "ok"]
    shapes = {}
    for kind, _, status, shape in res:
        if status == "ok":
            key = f"{kind} {'x'.join(map(str, shape))}"
            shapes[key] = shapes.get(key, 0) + 1
    report = {
        "decoded": len(res) - len(bad),
        "failed": len(bad),
        "failures": bad[:50],
        "shapes": shapes,
    }
    (out / "pixel_check.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))

    z = zipfile.ZipFile(archive)
    split = pd.read_parquet("data/manifest.parquet")[["image_path", "split"]]
    trainval = df.merge(split, on="image_path")
    trainval = trainval[trainval["split"] != "test"]  # keep the test split sealed
    pick = pd.concat(
        [
            trainval[trainval.binary_label == 1].sample(12, random_state=1),
            trainval[trainval.cutline_mask_path.notna()].sample(6, random_state=1),
            trainval[(trainval.binary_label == 0) & trainval.cutline_mask_path.isna()].sample(
                12, random_state=1
            ),
        ]
    )
    sheet(z, pick, out / "review_30_frames.jpg")
    audit = Path("data/mask_audit.parquet")
    if audit.exists():
        a = pd.read_parquet(audit)
        a = a[(a.strips > 0) & (a.other_regions > 0)]
        sus = trainval.merge(a[["sequence_id", "frame_index"]], on=["sequence_id", "frame_index"])
        sheet(z, sus, out / "review_strip_masks.jpg")
        print(f"strip review sheet: {len(sus)} frames")


if __name__ == "__main__":
    main()
