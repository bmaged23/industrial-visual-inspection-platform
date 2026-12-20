"""Render a data-overview video: one segment per class from train/val (never test), masks
overlaid, native 30 fps, H.264.

python scripts/data/render_data_overview.py --out reports/data_qa/data_overview.mp4 \
    [--archive TSfabrics.zip]

Without --archive the frames are read remotely from Figshare with HTTP range requests.
Defect masks are red, cutline masks orange. Each segment opens with a one-second title card.
"""

import argparse
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from visioninspect.data.archive import open_archive
from visioninspect.data.constants import FPS
from visioninspect.data.frames import decode_gray

RED, ORANGE = (40, 40, 255), (0, 150, 255)
_local = threading.local()


def _zip(a):
    if not hasattr(_local, "z"):
        _local.z = open_archive(a.archive, a.url, a.size)
    return _local.z


def _gray(z, rel):
    return decode_gray(z.read(rel))


def render(a, row):
    z = _zip(a)
    img = cv2.cvtColor(_gray(z, row.image_path), cv2.COLOR_GRAY2BGR)
    for col, rel in ((ORANGE, row.cutline_mask_path), (RED, row.defect_mask_path)):
        if isinstance(rel, str):
            m = (_gray(z, rel) >= 128).astype(np.uint8)
            over = img.copy()
            over[m > 0] = col
            img = cv2.addWeighted(over, 0.30, img, 0.70, 0)
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, cnts, -1, col, 2)
    cv2.rectangle(img, (0, 0), (img.shape[1], 30), (0, 0, 0), -1)
    txt = f"{row.split}  {row.sequence_id}  frame {row.frame_index}  {row.label_name}"
    cv2.putText(img, txt, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def title(shape, lines):
    img = np.zeros(shape, np.uint8)
    for i, t in enumerate(lines):
        scale = 1.1 if i == 0 else 0.7
        (w, _), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        y = shape[0] // 2 - 30 + i * 45
        cv2.putText(
            img,
            t,
            ((shape[1] - w) // 2, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return img


def segments(m, seconds):
    """(name, rows): the frames around the longest defect run of each class, plus cutline and
    plain normal segments."""
    n = seconds * FPS
    out = []
    pos = m[m.binary_label == 1]
    for name in sorted(pos.label_name.unique()):
        g = pos[pos.label_name == name].sort_values(["sequence_id", "frame_index"])
        run = (g.frame_index.diff() != 1) | (g.sequence_id != g.sequence_id.shift())
        g = g.assign(run=run.cumsum())
        best = g.groupby("run").size().idxmax()
        r = g[g.run == best]
        seq, mid = r.sequence_id.iloc[0], int(r.frame_index.median())
        out.append((name, seq, mid))
    cut = m[(m.binary_label == 0) & m.cutline_mask_path.notna()].sample(1, random_state=3).iloc[0]
    out.append(("normal_cutline", cut.sequence_id, int(cut.frame_index)))
    nor = m[(m.binary_label == 0) & m.cutline_mask_path.isna()].sample(1, random_state=5).iloc[0]
    out.append(("normal", nor.sequence_id, int(nor.frame_index)))
    res = []
    for name, seq, mid in out:
        s = m[m.sequence_id == seq].sort_values("frame_index")
        lo = max(int(s.frame_index.min()), mid - n // 2)
        res.append((name, s[(s.frame_index >= lo) & (s.frame_index < lo + n)]))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--manifest", default="data/manifest.parquet")
    ap.add_argument("--archive")
    ap.add_argument("--out", default="reports/data_qa/data_overview.mp4")
    ap.add_argument("--minutes", type=float, default=3.0)
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    ds = yaml.safe_load(Path(a.config).read_text())["dataset"]
    a.url, a.size = ds["url"], ds["size_bytes"]
    m = pd.read_parquet(a.manifest)
    m = m[m["split"] != "test"]  # the test split stays sealed
    names = sorted(m[m.binary_label == 1].label_name.unique())
    seconds = int(a.minutes * 60 / (len(names) + 2)) - 1
    segs = segments(m, seconds)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    w, h = ds["width"], ds["height"]
    ff = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            a.out,
        ],
        stdin=subprocess.PIPE,
    )
    with ThreadPoolExecutor(a.threads) as pool:
        for i, (name, rows) in enumerate(segs, 1):
            r0 = rows.iloc[0]
            card = title(
                (h, w, 3),
                [
                    f"{i}/{len(segs)}  {name.replace('_', ' ')}",
                    f"{r0.split} split, sequence {r0.sequence_id}",
                    f"frames {rows.frame_index.min()}-{rows.frame_index.max()} at {FPS} fps",
                    "red = defect mask, orange = cutline mask",
                ],
            )
            for _ in range(FPS):
                ff.stdin.write(card.tobytes())
            for img in pool.map(lambda r: render(a, r), rows.itertuples()):
                ff.stdin.write(img.tobytes())
            print(f"{name}: {len(rows)} frames from {r0.sequence_id}", flush=True)
    ff.stdin.close()
    ff.wait()
    print(a.out)


if __name__ == "__main__":
    main()
