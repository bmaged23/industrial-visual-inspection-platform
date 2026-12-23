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


def _line_mask(h, w, x0, y0, x1, y1, width, wobble, rng):
    """Anti-aliased polyline from (x0, y0) to (x1, y1), width in px, gentle wobble."""
    n = 40
    t = np.linspace(0, 1, n)
    xs, ys = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
    nx, ny = -(y1 - y0), x1 - x0
    norm = np.hypot(nx, ny) or 1.0
    off = wobble * np.sin(t * rng.uniform(2, 6) + rng.uniform(0, 6.3))
    pts = np.stack([xs + off * nx / norm, ys + off * ny / norm], 1)
    m = np.zeros((h * 4, w * 4), np.uint8)  # 4x supersampled, then averaged down
    cv2.polylines(m, [np.round(pts * 4).astype(np.int32)], False, 255, max(1, int(width * 4)))
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def color_deviation(img, rng):
    """One or two thin, sharp, dark near-horizontal lines across most of the width, slightly
    slanted (real ones are 2 to 9 px dark streaks; labels are drawn a few px wider)."""
    h, w = img.shape
    alpha = np.zeros((h, w), np.float32)
    for _ in range(int(rng.integers(1, 3))):
        y = rng.uniform(5, h - 5)
        slope = rng.uniform(-0.04, 0.04) * w
        x0 = rng.uniform(0, w * 0.3) if rng.random() < 0.5 else 0.0
        x1 = w - (rng.uniform(0, w * 0.3) if rng.random() < 0.5 else 0.0)
        line = _line_mask(h, w, x0, y, x1, y + slope, rng.uniform(2, 9), 1.5, rng)
        # Uneven darkness along the line, and ends that fade out (not cut off) unless the
        # line runs off the frame edge.
        line *= 0.55 + 0.45 * _low_freq(rng, (h, w), 25)
        xs = np.arange(w, dtype=np.float32)
        fade = np.ones(w, np.float32)
        if x0 > 0:
            fade *= np.clip((xs - x0) / rng.uniform(40, 100), 0, 1)
        if x1 < w:
            fade *= np.clip((x1 - xs) / rng.uniform(40, 100), 0, 1)
        line = cv2.GaussianBlur(line * fade[None, :], (0, 0), 0.8)
        alpha = np.maximum(alpha, line * rng.uniform(0.3, 0.75))
    return alpha, None


def dropped_stitch(img, rng):
    """A dark vertical line along the knit direction, 2 to 5 px wide, usually the full frame
    height, slightly slanted and wavy (real dropped stitches look like this)."""
    h, w = img.shape
    x = rng.uniform(20, w - 20)
    y0 = 0.0 if rng.random() < 0.8 else rng.uniform(0, h / 2)
    y1 = float(h) if rng.random() < 0.8 else rng.uniform(h / 2, h)
    line = _line_mask(h, w, x, y0, x + rng.uniform(-12, 12), y1, rng.uniform(2, 5), 2.0, rng)
    line *= 0.7 + 0.3 * _low_freq(rng, (h, w), 30)
    return line * rng.uniform(0.25, 0.5), None


def oil_stain(img, rng):
    """A soft dark vertical streak that tapers (wide at one end), running along the fabric,
    as in the real examples: 20 to 60 px wide, soft edges, most of the frame height."""
    h, w = img.shape
    x = rng.uniform(30, w - 30)
    wide, narrow = rng.uniform(20, 60), rng.uniform(5, 15)
    if rng.random() < 0.5:
        wide, narrow = narrow, wide
    y0 = 0 if rng.random() < 0.7 else int(rng.uniform(0, h / 3))
    y1 = h if rng.random() < 0.7 else int(rng.uniform(2 * h / 3, h))
    drift = rng.uniform(-15, 15)
    m = np.zeros((h, w), np.float32)
    for y in range(y0, y1):
        t = (y - y0) / max(1, y1 - y0 - 1)
        cx, half = x + drift * t, (narrow + (wide - narrow) * t) / 2
        m[y, max(0, int(cx - half)) : min(w, int(cx + half) + 1)] = 1
    alpha = _soft(m, 8.0) * (0.75 + 0.25 * _low_freq(rng, (h, w), 25))
    return alpha * rng.uniform(0.15, 0.35), None


def distortion(img, rng):
    """A small pulled area of the knit: a short (25 to 70 px by 8 to 25 px) local warp with
    slight darkening, like the small kinks in the real examples."""
    h, w = img.shape
    cx, cy = rng.uniform(40, w - 40), rng.uniform(20, h - 20)
    ax, ay = rng.uniform(12, 35), rng.uniform(4, 12)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.exp(-(((xx - cx) / ax) ** 2 + ((yy - cy) / ay) ** 2))
    amp = rng.uniform(3, 7)
    dx = amp * d * np.sin((xx - cx) / ax * np.pi)
    dy = amp * d * rng.choice([-1.0, 1.0])
    mx, my = (xx + dx).astype(np.float32), (yy + dy).astype(np.float32)
    warped = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    warped = np.clip(warped.astype(np.float32) * (1 - 0.25 * d), 0, 255).astype(np.uint8)
    return None, (warped, d > 0.2)


# Real color deviation labels are drawn a few px wider than the dark line itself.
LABEL_PAD = {"color_deviation": 4}

# Types used in training (Bola's review, 2026-12-23): dropped stitch has 167 real train
# frames (repeat those instead) and the synthetic distortion did not look like the real one.
TRAIN_TYPES = ("color_deviation", "oil_stain")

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
    mask = np.abs(alpha) > 0.3 * np.abs(alpha).max()
    pad = LABEL_PAD.get(kind, 0)
    if pad:
        mask = cv2.dilate(mask.astype(np.uint8), np.ones((2 * pad + 1, 2 * pad + 1), np.uint8)) > 0
    return out, mask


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
