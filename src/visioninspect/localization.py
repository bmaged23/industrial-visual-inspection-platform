"""Mask to regions, letterbox geometry and severity (spec page 5)."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Region:
    box: tuple[int, int, int, int]  # x, y, width, height in original pixels
    centroid: tuple[float, float]
    area_px: int
    area_percent: float
    severity: str


def severity(area_percent: float | None, medium: float = 0.1, critical: float = 0.5) -> str:
    """Heuristic bins. ``None`` means nothing was localized, so severity is unknown."""
    if area_percent is None:
        return "unknown"
    if area_percent <= 0:
        return "none"
    if area_percent < medium:
        return "low"
    return "medium" if area_percent < critical else "critical"


def regions_from_mask(mask: np.ndarray, medium: float = 0.1, critical: float = 0.5) -> list[Region]:
    """8-connected regions of a binary mask. Their areas sum to the union area."""
    n, _, stats, centers = cv2.connectedComponentsWithStats(
        (mask > 0).astype(np.uint8), connectivity=8
    )
    out = []
    for k in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[k])
        pct = 100.0 * area / mask.size
        cx, cy = map(float, centers[k])
        out.append(Region((x, y, w, h), (cx, cy), area, pct, severity(pct, medium, critical)))
    return out


@dataclass(frozen=True)
class Letterbox:
    """Aspect-preserving resize plus centred padding, and its inverse."""

    src: tuple[int, int]  # width, height
    dst: tuple[int, int]

    @property
    def inner(self) -> tuple[int, int, int, int]:
        """Left, top, width, height of the image content inside the padded canvas."""
        scale = min(self.dst[0] / self.src[0], self.dst[1] / self.src[1])
        w, h = round(self.src[0] * scale), round(self.src[1] * scale)
        return (self.dst[0] - w) // 2, (self.dst[1] - h) // 2, w, h

    def apply(self, img: np.ndarray, interpolation: int = cv2.INTER_AREA, pad: int = 0):
        x, y, w, h = self.inner
        out = np.full((self.dst[1], self.dst[0], *img.shape[2:]), pad, img.dtype)
        out[y : y + h, x : x + w] = cv2.resize(img, (w, h), interpolation=interpolation)
        return out

    def valid_mask(self) -> np.ndarray:
        """True where the padded canvas holds image content (metrics exclude the rest)."""
        x, y, w, h = self.inner
        m = np.zeros((self.dst[1], self.dst[0]), bool)
        m[y : y + h, x : x + w] = True
        return m

    def invert_map(self, score: np.ndarray) -> np.ndarray:
        x, y, w, h = self.inner
        return cv2.resize(score[y : y + h, x : x + w], self.src, interpolation=cv2.INTER_LINEAR)

    def box_to_dst(self, box):
        """x1, y1, x2, y2 from original to padded coordinates."""
        x, y, w, h = self.inner
        sx, sy = w / self.src[0], h / self.src[1]
        return box[0] * sx + x, box[1] * sy + y, box[2] * sx + x, box[3] * sy + y

    def box_to_src(self, box):
        x, y, w, h = self.inner
        sx, sy = self.src[0] / w, self.src[1] / h
        return (box[0] - x) * sx, (box[1] - y) * sy, (box[2] - x) * sx, (box[3] - y) * sy


def boxes_from_mask(mask: np.ndarray) -> np.ndarray:
    """x1, y1, x2, y2 boxes (x2, y2 exclusive) of 8-connected regions, shape (N, 4)."""
    regs = regions_from_mask(mask)
    return np.array(
        [(x, y, x + w, y + h) for (x, y, w, h) in (r.box for r in regs)], float
    ).reshape(-1, 4)


def yolo_labels(
    mask: np.ndarray, class_id: int = 0
) -> list[tuple[int, float, float, float, float]]:
    """YOLO rows (class, cx, cy, w, h normalised to [0, 1]) from defect mask components."""
    h, w = mask.shape
    return [
        (class_id, (x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h)
        for x1, y1, x2, y2 in boxes_from_mask(mask)
    ]
