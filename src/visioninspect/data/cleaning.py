"""Annotation cleaning rule (decided 2026-12-17 from train/val QA, before any model results;
applied identically to every split so the test split stays sealed).

1. Defect masks that contain a full-height narrow strip (a cutline shape) AND another region:
   the strip components are removed and the other regions kept (54 masks: 41+2 missed_stitch,
   11 hole). Strip-only masks are left alone: in dropped_stitch the stitch line is the defect.
2. Frames whose label is normal but which carry a strip-only defect mask (10 frames of
   T1_S164_I192_1, 258-267) are normal: binary_label 0 and no defect mask.

A strip is an 8-connected component at least 95% of the image height and at most 60 px wide
(the same test as scripts/data/audit_masks.py).
"""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from visioninspect.data.labels import DEFECT_CODES

STRIP_MIN_HEIGHT = 0.95
STRIP_MAX_WIDTH = 60


def strip_components(mask: np.ndarray) -> tuple[np.ndarray, int, int]:
    """(labels, strip ids as a boolean lookup, number of non-strip components)."""
    n, comp, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    is_strip = np.zeros(n, bool)
    for k in range(1, n):
        _, _, w, h, _ = stats[k]
        is_strip[k] = h >= STRIP_MIN_HEIGHT * mask.shape[0] and w <= STRIP_MAX_WIDTH
    return comp, is_strip, int((~is_strip[1:]).sum())


def clean_defect_mask(mask: np.ndarray) -> np.ndarray:
    """Remove cutline-like strips from a defect mask that also has another region."""
    comp, is_strip, others = strip_components(mask)
    if not is_strip.any() or others == 0:
        return mask
    return mask & ~is_strip[comp]


def relabel_conflicts(df: pd.DataFrame) -> pd.DataFrame:
    """Rule 2 on a manifest/index: normal-labelled frames with a defect mask become normal.

    Run after the split is allocated, so the frozen split does not move. The archive's
    label_conflict flag is kept for traceability; ``cleaned`` marks the changed rows.
    """
    df = df.copy()
    fix = (
        df["label_conflict"] & ~df["label_code"].isin(DEFECT_CODES) & df["defect_mask_path"].notna()
    )
    df["cleaned"] = fix
    df.loc[fix, "binary_label"] = 0
    df.loc[fix, "defect_mask_path"] = None
    return df
