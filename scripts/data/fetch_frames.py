"""Copy a window of frames of one TSFabrics sequence to a folder, for local demos and soak tests.

Reads the archive remotely with HTTP range requests (only the zip directory, the sequence's
label CSV and the chosen frames are downloaded), or from a local copy with --archive. Writes the
frames as PNG named by frame number, the defect masks under masks/, and labels.csv.

  python scripts/data/fetch_frames.py --sequence T1_S164_I36_1 --frames 600 --out demo_frames
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from visioninspect.data.archive import ROOT, open_archive


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--archive", help="local TSfabrics.zip; omit to read it remotely")
    ap.add_argument("--sequence", required=True)
    ap.add_argument("--frames", type=int, default=600, help="window length")
    ap.add_argument("--start", type=int, help="first frame; default: centred on the defects")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    ds = yaml.safe_load(Path(a.config).read_text())["dataset"]
    zf = open_archive(a.archive, ds["url"], ds["size_bytes"])
    names = {i.filename for i in zf.infolist()}
    with zf.open(f"{ROOT}/CSV/{a.sequence}.csv") as fh:
        lab = pd.read_csv(fh, encoding="utf-8-sig")
    lab["frame"] = lab["FileName"].map(lambda f: int(Path(f).stem))
    lab = lab.sort_values("frame").reset_index(drop=True)
    if a.start is None:
        bad = lab.loc[lab["Label"] != 0, "frame"].to_numpy()
        mid = int(np.median(bad)) if len(bad) else int(lab["frame"].iloc[len(lab) // 2])
        a.start = max(int(lab["frame"].iloc[0]), mid - a.frames // 2)
    win = lab[lab["frame"].between(a.start, a.start + a.frames - 1)]
    out = Path(a.out)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    for k, r in enumerate(win.itertuples(), 1):
        stem = Path(r.FileName).stem
        img = f"{ROOT}/IMAGE/{a.sequence}/{r.FileName}"
        if img not in names:
            img = next(n for n in names if n.startswith(f"{ROOT}/IMAGE/{a.sequence}/{stem}."))
        (out / f"{r.frame:06d}.png").write_bytes(zf.read(img))
        for n in (f"{ROOT}/ANNOTATION/{a.sequence}/defect/{stem}.png",):
            if n in names:
                (out / "masks" / f"{r.frame:06d}.png").write_bytes(zf.read(n))
        if k % 100 == 0:
            print(f"{k}/{len(win)} frames", flush=True)
    win[["frame", "FileName", "Label"]].to_csv(out / "labels.csv", index=False)
    print(
        f"{a.sequence}: frames {a.start}..{a.start + len(win) - 1} -> {out} "
        f"({int((win['Label'] != 0).sum())} defect frames)"
    )


if __name__ == "__main__":
    main()
