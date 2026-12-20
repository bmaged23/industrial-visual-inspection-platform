"""M1.1: decode every defect mask and look for annotation problems.

Counts empty or grey-valued masks, wrong sizes, and narrow full-height strips. Cutlines are narrow
full-height strips, so one inside a defect mask may be a normal cutline annotated as a defect.
Dropped stitches ("V line") legitimately look like that too, hence the count per class.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from visioninspect.data.archive import open_archive
from visioninspect.postprocessing.localization import regions_from_mask


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--archive", help="local TSfabrics.zip; omit to read it remotely")
    ap.add_argument("--index", default="data/index.parquet")
    ap.add_argument("--out", default="data/mask_audit.parquet")
    ap.add_argument("--report", default="reports/data_qa/mask_audit.json")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    ds, thr = cfg["dataset"], cfg["mask_threshold"]
    zf = open_archive(a.archive, ds["url"], ds["size_bytes"])
    df = pd.read_parquet(a.index)
    df = df[df["defect_mask_path"].notna()].copy()
    # Read in archive order so remote reads stay sequential.
    df["_at"] = [zf.getinfo(p).header_offset for p in df["defect_mask_path"]]
    rows = []
    for r in df.sort_values("_at").itertuples():
        raw = np.frombuffer(zf.read(r.defect_mask_path), np.uint8)
        m = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise ValueError(f"cannot decode {r.defect_mask_path}")
        regions = regions_from_mask(m >= thr)
        strips = [x for x in regions if x.box[3] >= 0.95 * m.shape[0] and x.box[2] <= 60]
        rows.append(
            {
                "sequence_id": r.sequence_id,
                "frame_index": r.frame_index,
                "label_name": r.label_name,
                "size_ok": m.shape == (ds["height"], ds["width"]),
                "grey_px": int(((m > 0) & (m < 255)).sum()),
                "regions": len(regions),
                "area_percent": sum(x.area_percent for x in regions),
                "strips": len(strips),
                "other_regions": len(regions) - len(strips),
            }
        )
    out = pd.DataFrame(rows)
    out.to_parquet(a.out, index=False)
    per_class = {}
    for name, g in out.groupby("label_name"):
        per_class[name] = {
            "masks": len(g),
            "with_full_height_strip": int((g["strips"] > 0).sum()),
            "strip_and_other_region": int(((g["strips"] > 0) & (g["other_regions"] > 0)).sum()),
            "median_area_percent": round(float(g["area_percent"].median()), 3),
        }
    report = {
        "masks": len(out),
        "wrong_size": int((~out["size_ok"]).sum()),
        "empty_after_threshold": int((out["regions"] == 0).sum()),
        "masks_with_grey_pixels": int((out["grey_px"] > 0).sum()),
        "per_class": per_class,
    }
    Path(a.report).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
