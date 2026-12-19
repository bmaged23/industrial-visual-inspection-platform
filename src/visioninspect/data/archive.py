"""Read the TSFabrics zip, either from disk or remotely with HTTP range requests."""

from __future__ import annotations

import io
import re
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from visioninspect.data.labels import DEFECT_CODES, LABELS

ROOT = "TSfabrics"
_SEQ = re.compile(r"^T(\d+)_S(\d+)_I(\d+)_(\d+)$")


class HttpRangeFile(io.RawIOBase):
    """Seekable read-only view of a URL whose server supports Range."""

    def __init__(self, url: str, size: int, timeout: float = 120):
        self.url, self.size, self.timeout = url, size, timeout
        self.pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = offset + {0: 0, 1: self.pos, 2: self.size}[whence]
        return self.pos

    def readinto(self, buf) -> int:
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(buf), self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            if r.status != 206:
                raise OSError(f"server ignored the Range request (HTTP {r.status})")
            data = r.read()
        buf[: len(data)] = data
        self.pos += len(data)
        return len(data)


def open_archive(path: str | Path | None, url: str, size: int) -> zipfile.ZipFile:
    if path is not None:
        return zipfile.ZipFile(path)
    return zipfile.ZipFile(io.BufferedReader(HttpRangeFile(url, size), 1 << 20))


def parse_sequence_id(seq: str) -> dict:
    """``T1_S148_I108_2`` -> texture 1, 148 frames per rotation, grey level 108, take 2.

    ``group_id`` drops the take number: takes of one condition may show the same roll, so they
    must never be separated by a split.
    """
    m = _SEQ.match(seq)
    if not m:
        raise ValueError(f"unexpected sequence id: {seq}")
    t, s, i, take = map(int, m.groups())
    return {
        "texture": t,
        "frames_per_rotation": s,
        "grey_level": i,
        "take": take,
        "group_id": f"T{t}_S{s}_I{i}",
    }


def build_index(zf: zipfile.ZipFile) -> pd.DataFrame:
    """One row per frame, joining images, masks and CSV labels. Reads no pixel data."""
    images, masks, csvs = {}, {"defect": {}, "cutline": {}}, {}
    for info in zf.infolist():
        if info.is_dir():
            continue
        parts = info.filename.split("/")
        if parts[0] != ROOT:
            continue
        if parts[1] == "IMAGE":
            images[parts[2], Path(parts[3]).stem] = info
        elif parts[1] == "ANNOTATION":
            masks[parts[3]][parts[2], Path(parts[4]).stem] = info.filename
        elif parts[1] == "CSV":
            csvs[Path(parts[2]).stem] = info.filename

    codes = {}
    for seq, name in csvs.items():
        with zf.open(name) as fh:
            table = pd.read_csv(fh, encoding="utf-8-sig")
        for fname, label in zip(table["FileName"], table["Label"], strict=True):
            codes[seq, Path(fname).stem] = int(label)

    orphans = (set(masks["defect"]) | set(masks["cutline"]) | set(codes)) - set(images)
    if orphans:
        raise ValueError(f"{len(orphans)} masks/labels have no image, e.g. {sorted(orphans)[:3]}")
    unlabeled = set(images) - set(codes)
    if unlabeled:
        raise ValueError(f"{len(unlabeled)} images have no label, e.g. {sorted(unlabeled)[:3]}")

    rows = []
    for (seq, stem), info in sorted(images.items(), key=lambda kv: kv[0]):
        code = codes[seq, stem]
        defect = masks["defect"].get((seq, stem))
        rows.append(
            {
                "sequence_id": seq,
                "frame_index": int(stem),
                "image_path": info.filename,
                "defect_mask_path": defect,
                "cutline_mask_path": masks["cutline"].get((seq, stem)),
                "label_code": code,
                "label_name": LABELS[code],
                # The authors count frames with a defect mask but label 1 as anomalous.
                "binary_label": int(code in DEFECT_CODES or defect is not None),
                "label_conflict": (code in DEFECT_CODES) != (defect is not None),
                "image_bytes": info.file_size,
                "image_crc32": f"{info.CRC:08x}",
                **parse_sequence_id(seq),
            }
        )
    return pd.DataFrame(rows).sort_values(["sequence_id", "frame_index"], ignore_index=True)


def count_runs(frames: pd.DataFrame) -> int:
    """Contiguous runs of defect frames. A proxy only, NOT verified physical events."""
    n = 0
    for _, g in frames[frames["binary_label"] == 1].groupby("sequence_id"):
        n += 1 + int((g["frame_index"].sort_values().diff() > 1).sum())
    return n
