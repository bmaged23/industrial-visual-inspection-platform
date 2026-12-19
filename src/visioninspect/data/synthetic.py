"""Synthetic TSFabrics-shaped archive for tests and smoke runs. NOT real data.

Writes ``TSfabrics/IMAGE/<seq>/<frame>.jpeg``, ``ANNOTATION/<seq>/{defect,cutline}/<frame>.png``
and ``CSV/<seq>.csv`` so that ``build_index`` and every downstream script run unchanged.
A knit-like periodic texture scrolls downwards; normal cutlines are bright full-width bands;
defects are dark ellipses that move with the fabric for a few frames.
Results computed on it must never be reported as model results.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import cv2
import numpy as np


def _texture(h: int, w: int, phase: float, rng: np.random.Generator) -> np.ndarray:
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    img = 128 + 30 * np.sin(2 * np.pi * x / 8) * np.sin(2 * np.pi * (y + phase) / 6)
    return img + rng.normal(0, 4, (h, w))


def make_archive(
    path: str | Path,
    sequences: tuple[str, ...] = (
        "T1_S148_I108_1",
        "T1_S174_I111_1",
        "T2_S262_I45_1",
        "T2_S287_I185_1",
        "T3_S165_I178_1",
        "T3_S165_I175_1",
    ),
    frames: int = 40,
    size: tuple[int, int] = (80, 64),
    defect_prob: float = 0.08,
    seed: int = 0,
) -> Path:
    """Write a zip at ``path``. ``size`` is (width, height). Every sequence has defects."""
    path = Path(path)
    w, h = size
    rng = np.random.default_rng(seed)
    speed = 3.0
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        for seq in sequences:
            rows = ["FileName,Label"]
            active: list[list[float]] = []
            forced = int(rng.integers(2, frames - 6))
            for f in range(1, frames + 1):
                if not active and (rng.random() < defect_prob or f == forced):
                    life = int(rng.integers(3, 6))
                    active.append(
                        [
                            rng.uniform(4, h / 2),
                            rng.uniform(10, w - 10),
                            rng.uniform(2, 5),
                            rng.uniform(3, 7),
                            life,
                        ]
                    )
                img = _texture(h, w, f * speed, rng)
                yy, xx = np.mgrid[0:h, 0:w]
                defect = np.zeros((h, w), bool)
                for cy, cx, ry, rx, _ in active:
                    defect |= ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1
                img[defect] = 35
                cut = np.zeros((h, w), bool)
                if f % 9 == 0:
                    y0 = int((f * 7) % (h - 3))
                    cut[y0 : y0 + 3] = True
                    img[cut] = 225
                name = f"{f:06d}"
                ok, jpg = cv2.imencode(".jpeg", np.clip(img, 0, 255).astype(np.uint8))
                assert ok
                z.writestr(f"TSfabrics/IMAGE/{seq}/{name}.jpeg", jpg.tobytes())
                if defect.any():
                    z.writestr(
                        f"TSfabrics/ANNOTATION/{seq}/defect/{name}.png",
                        cv2.imencode(".png", defect.astype(np.uint8) * 255)[1].tobytes(),
                    )
                if cut.any():
                    z.writestr(
                        f"TSfabrics/ANNOTATION/{seq}/cutline/{name}.png",
                        cv2.imencode(".png", cut.astype(np.uint8) * 255)[1].tobytes(),
                    )
                label = 4 if defect.any() else (2 if cut.any() else 1)
                rows.append(f"{name}.png,{label}")
                for a in active:
                    a[0] += speed
                    a[4] -= 1
                active = [a for a in active if a[4] > 0 and a[0] - a[2] < h]
            z.writestr(f"TSfabrics/CSV/{seq}.csv", "\n".join(rows) + "\n")
    return path


def synthetic_manifest(path: str | Path, **kw):
    """Archive plus a manifest with a simple whole-sequence split (tests only)."""
    from visioninspect.data.archive import build_index

    archive = make_archive(path, **kw)
    with zipfile.ZipFile(archive) as z:
        df = build_index(z)
    seqs = sorted(df["sequence_id"].unique())
    split = {
        s: ("train" if i < len(seqs) - 2 else ("val" if i == len(seqs) - 2 else "test"))
        for i, s in enumerate(seqs)
    }
    df["split"] = df["sequence_id"].map(split)
    return archive, df
