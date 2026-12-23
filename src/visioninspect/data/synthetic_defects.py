"""Synthetic rare defects drawn on real normal training frames (training data only).

The old split has no training frames of color deviation or distortion and only 15 of oil
stain, so a detector cannot learn those types. These generators add them on top of normal
train frames, keeping the fabric texture (multiplicative darkening, small warps) and
returning the exact mask, from which YOLO boxes are derived like for real defects.

Never apply them to validation or test frames: scores must stay on real defects only.
"""

from __future__ import annotations

import cv2
import numpy as np

TYPES = ("color_deviation", "dropped_stitch", "oil_stain", "distortion")


def _soft(mask: np.ndarray, sigma: float) -> np.ndarray:
    k = int(sigma * 3) * 2 + 1
    return cv2.GaussianBlur(mask.astype(np.float32), (k, k), sigma)


def _low_freq(rng, shape, scale: int = 40) -> np.ndarray:
    """Smooth random field in [0, 1], for uneven strength along a defect."""
    h, w = shape
    small = rng.random((max(2, h // scale), max(2, w // scale))).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC).clip(0, 1)


def color_deviation(img, rng):
    """One or two dark horizontal bands (grey-level deviation across the fabric width)."""
    h, w = img.shape
    alpha = np.zeros((h, w), np.float32)
    for _ in range(int(rng.integers(1, 3))):
        cy, bh = int(rng.integers(20, h - 20)), int(rng.integers(5, 30))
        x0 = int(rng.integers(0, w // 3)) if rng.random() < 0.5 else 0
        x1 = w - (int(rng.integers(0, w // 3)) if rng.random() < 0.5 else 0)
        band = np.zeros((h, w), np.float32)
        band[max(0, cy - bh // 2) : cy + bh // 2 + 1, x0:x1] = 1
        band = _soft(band, max(1.5, bh / 4)) * (0.6 + 0.4 * _low_freq(rng, (h, w), 80))
        alpha = np.maximum(alpha, band * rng.uniform(0.12, 0.35))
    return alpha, None


def dropped_stitch(img, rng):
    """A thin vertical line along the knit direction, slightly wavy, darker or brighter."""
    h, w = img.shape
    x, width = rng.uniform(30, w - 30), rng.uniform(1.5, 4.5)
    y0 = int(rng.integers(0, h // 2)) if rng.random() < 0.5 else 0
    y1 = h - (int(rng.integers(0, h // 2)) if rng.random() < 0.5 else 0)
    ys = np.arange(h, dtype=np.float32)
    xs = x + rng.uniform(1, 4) * np.sin(ys / rng.uniform(40, 120) + rng.uniform(0, 6.3))
    line = np.zeros((h, w), np.float32)
    for y in range(y0, y1):
        a, b = int(xs[y] - width / 2), int(np.ceil(xs[y] + width / 2))
        line[y, max(0, a) : min(w, b)] = 1
    line = _soft(line, 0.8)
    strength = rng.uniform(0.15, 0.4) * (1 if rng.random() < 0.7 else -0.6)  # mostly darker
    return line * strength, None


def oil_stain(img, rng):
    """Irregular soft dark blob: a union of a few ellipses, blurred, texture kept."""
    h, w = img.shape
    cx, cy, r = rng.uniform(60, w - 60), rng.uniform(60, h - 60), rng.uniform(15, 60)
    blob = np.zeros((h, w), np.uint8)
    for _ in range(int(rng.integers(3, 7))):
        c = (int(cx + rng.normal(0, r / 2)), int(cy + rng.normal(0, r / 2)))
        axes = (int(rng.uniform(0.4, 1) * r), int(rng.uniform(0.4, 1) * r))
        cv2.ellipse(blob, c, axes, rng.uniform(0, 180), 0, 360, 1, -1)
    alpha = _soft(blob, r / 6) * (0.7 + 0.3 * _low_freq(rng, (h, w), 20))
    return alpha * rng.uniform(0.15, 0.4), None


def distortion(img, rng):
    """Local warp of the knit (a pulled area): smooth displacement inside a disc."""
    h, w = img.shape
    cx, cy, r = rng.uniform(80, w - 80), rng.uniform(80, h - 80), rng.uniform(30, 90)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * (r / 2) ** 2)))
    amp = rng.uniform(4, 12)
    ang = rng.uniform(0, 2 * np.pi)
    dx, dy = amp * d * np.cos(ang), amp * d * np.sin(ang)
    mx, my = (xx + dx).astype(np.float32), (yy + dy).astype(np.float32)
    warped = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return None, (warped, np.hypot(dx, dy) > 1.0)


GENERATORS = {
    "color_deviation": color_deviation,
    "dropped_stitch": dropped_stitch,
    "oil_stain": oil_stain,
    "distortion": distortion,
}


def add_defect(img: np.ndarray, kind: str, rng: np.random.Generator):
    """(image with the defect, boolean mask) for a uint8 grey frame."""
    alpha, warp = GENERATORS[kind](img, rng)
    if warp is not None:
        out, mask = warp
        return out, mask
    out = img.astype(np.float32) * (1 - alpha)
    out = np.clip(out, 0, 255).astype(np.uint8)
    return out, np.abs(alpha) > 0.3 * np.abs(alpha).max()


def montage(items, cols: int = 4, width: int = 400) -> np.ndarray:
    """Grid of (title, image, mask) for review: image on the left, mask outline in red."""
    tiles = []
    for title, img, mask in items:
        bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        cnts, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        side = bgr.copy()
        cv2.drawContours(side, cnts, -1, (0, 0, 255), 2)
        pair = np.hstack([bgr, side])
        s = width * 2 / pair.shape[1]
        pair = cv2.resize(pair, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        cv2.putText(pair, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        tiles.append(pair)
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)]
    return np.vstack(rows)
