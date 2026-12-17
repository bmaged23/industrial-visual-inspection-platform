"""Decode frames and masks referenced by the manifest, from the zip or an extracted copy."""

from __future__ import annotations

import zipfile
from pathlib import Path

import cv2
import numpy as np

MASK_THRESHOLD = 128  # configs/data.yaml: some masks have grey edge pixels


class FrameStore:
    """Reads manifest paths (``TSfabrics/...``) from a zip file or an extracted directory.

    ``root`` is either the zip itself or the directory that contains ``TSfabrics/``.
    """

    def __init__(self, root: str | Path, mask_threshold: int = MASK_THRESHOLD):
        self.root = Path(root)
        self.mask_threshold = mask_threshold
        self._zip = zipfile.ZipFile(self.root) if self.root.is_file() else None

    def read_bytes(self, rel: str) -> bytes:
        if self._zip is not None:
            return self._zip.read(rel)
        return (self.root / rel).read_bytes()

    def _decode(self, rel: str) -> np.ndarray:
        buf = np.frombuffer(self.read_bytes(rel), np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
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
        return (
            img,
            self.mask(row.get("defect_mask_path"), img.shape),
            self.mask(row.get("cutline_mask_path"), img.shape),
        )

    def close(self) -> None:
        if self._zip is not None:
            self._zip.close()
