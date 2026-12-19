"""Decode frames and masks referenced by the manifest, from the zip or an extracted copy."""

from __future__ import annotations

import os
import zipfile
from pathlib import Path

import cv2
import numpy as np

from visioninspect.data.cleaning import clean_defect_mask

MASK_THRESHOLD = 128  # configs/data.yaml: some masks have grey edge pixels


def decode_gray(data: bytes) -> np.ndarray | None:
    """PNG/JPEG bytes -> uint8 grayscale H x W (None if undecodable)."""
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)


class FrameStore:
    """Reads manifest paths (``TSfabrics/...``) from a zip file or an extracted directory.

    ``root`` is either the zip itself or the directory that contains ``TSfabrics/``.
    """

    def __init__(self, root: str | Path, mask_threshold: int = MASK_THRESHOLD, clean: bool = True):
        self.root = Path(root)
        self.mask_threshold = mask_threshold
        self.clean = clean  # data/cleaning.py rule 1 on defect masks
        self._is_zip = self.root.is_file()
        self._zip = zipfile.ZipFile(self.root) if self._is_zip else None
        self._pid = os.getpid()

    def _archive(self) -> zipfile.ZipFile:
        # DataLoader workers are forked: a shared file descriptor shares its offset between
        # processes, so concurrent zip reads would interleave. Reopen once per process.
        if self._pid != os.getpid():
            self._zip = zipfile.ZipFile(self.root)
            self._pid = os.getpid()
        return self._zip

    def read_bytes(self, rel: str) -> bytes:
        if self._is_zip:
            return self._archive().read(rel)
        return (self.root / rel).read_bytes()

    def _decode(self, rel: str) -> np.ndarray:
        img = decode_gray(self.read_bytes(rel))
        if img is None:
            raise ValueError(f"cannot decode {rel}")
        return img

    def image(self, rel: str) -> np.ndarray:
        """uint8 grayscale, H x W."""
        return self._decode(rel)

    def mask(self, rel: str | None, shape: tuple[int, int]) -> np.ndarray:
        """Boolean mask; a missing path is an empty mask of ``shape`` (H, W)."""
        if rel is None or (isinstance(rel, float) and np.isnan(rel)):
            return np.zeros(shape, bool)
        m = self._decode(rel)
        if m.shape != shape:
            raise ValueError(f"mask {rel} is {m.shape}, image is {shape}")
        return m >= self.mask_threshold

    def sample(self, row) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(image, defect mask, cutline mask) for one manifest row."""
        img = self.image(row["image_path"])
        defect = self.mask(row.get("defect_mask_path"), img.shape)
        if self.clean:
            defect = clean_defect_mask(defect)
        return (
            img,
            defect,
            self.mask(row.get("cutline_mask_path"), img.shape),
        )

    def close(self) -> None:
        if self._zip is not None and self._pid == os.getpid():
            self._zip.close()

    def __getstate__(self):
        d = self.__dict__.copy()
        d["_zip"], d["_pid"] = None, -1  # spawn-started workers reopen lazily
        return d
