"""M1.1: index every frame and cross-check labels against masks, without decoding pixels.

Works remotely (about 14 MB of range requests) or on a local copy with --archive.
"""

import argparse
import json
from pathlib import Path

import yaml

from visioninspect.data.archive import build_index, count_runs, open_archive


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--archive", help="local TSfabrics.zip; omit to read it remotely")
    ap.add_argument("--out", default="data/index.parquet")
    ap.add_argument("--report", default="reports/data_qa/inventory.json")
    a = ap.parse_args()
    ds = yaml.safe_load(Path(a.config).read_text())["dataset"]
    df = build_index(open_archive(a.archive, ds["url"], ds["size_bytes"]))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)

    gaps = df.groupby("sequence_id")["frame_index"].apply(lambda s: int((s.diff() > 1).sum()))
    conflicts = df[df["label_conflict"]]
    dup = df.duplicated(["image_crc32", "image_bytes"], keep=False)
    report = {
        "source": a.archive or ds["url"],
        "pixel_data_checked": False,
        "frames": len(df),
        "sequences": int(df["sequence_id"].nunique()),
        "condition_groups": int(df["group_id"].nunique()),
        "label_counts": df["label_name"].value_counts().to_dict(),
        "defect_masks": int(df["defect_mask_path"].notna().sum()),
        "cutline_masks": int(df["cutline_mask_path"].notna().sum()),
        "sequences_with_defects": int(df[df.binary_label == 1]["sequence_id"].nunique()),
        "contiguous_defect_runs": count_runs(df),
        "frame_number_gaps": int(gaps.sum()),
        "byte_identical_frames": int(dup.sum()),
        "label_mask_conflicts": [
            f"{r.sequence_id}/{r.frame_index:06d} label={r.label_code} "
            f"defect_mask={isinstance(r.defect_mask_path, str)}"
            for r in conflicts.itertuples()
        ],
    }
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
