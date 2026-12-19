"""Pixel map -> mask -> regions with area and severity in original pixels (spec M3.1-M3.2)."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np

from visioninspect.postprocessing.localization import Letterbox, Region, regions_from_mask, severity


@dataclass(frozen=True)
class PostprocessConfig:
    pixel_threshold: float
    open_kernel: int = 0  # validation-tuned morphology; 0 disables
    min_region_px: int = 1
    medium: float = 0.1
    critical: float = 0.5


@dataclass
class FrameLocalization:
    mask: np.ndarray  # bool, original coordinates
    regions: list[Region]
    total_area_px: int
    total_area_percent: float  # union / valid inspected pixels, no double counting
    severity: str
    basis: str  # "mask" | "box_estimate" | "none"

    def summary(self) -> dict:
        return {
            "regions": [asdict(r) for r in self.regions],
            "total_area_px": self.total_area_px,
            "total_area_percent": self.total_area_percent,
            "severity": self.severity,
            "severity_basis": self.basis,
        }


_ORDER = {"unknown": -1, "none": 0, "low": 1, "medium": 2, "critical": 3}


def worst(levels) -> str:
    return max(levels, key=_ORDER.__getitem__, default="none")


def localize(
    score_map: np.ndarray, cfg: PostprocessConfig, letterbox: Letterbox | None = None
) -> FrameLocalization:
    """Threshold a continuous map (in network coordinates if ``letterbox`` is given)."""
    m = letterbox.invert_map(score_map.astype(np.float32)) if letterbox else score_map
    mask = m >= cfg.pixel_threshold
    if cfg.open_kernel:
        k = np.ones((cfg.open_kernel, cfg.open_kernel), np.uint8)
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, k).astype(bool)
    if cfg.min_region_px > 1:
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        small = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] < cfg.min_region_px)
        mask = mask & ~np.isin(lab, small[small > 0])
    regs = regions_from_mask(mask, cfg.medium, cfg.critical)
    area = int(sum(r.area_px for r in regs))
    pct = 100.0 * area / mask.size
    return FrameLocalization(
        mask, regs, area, pct, worst(r.severity for r in regs) if regs else "none", "mask"
    )


def box_only(boxes, frame_hw, medium=0.1, critical=0.5) -> FrameLocalization:
    """YOLO boxes: severity is an estimate from box area (a box is not a segmented area)."""
    h, w = frame_hw
    regs = []
    for x1, y1, x2, y2 in np.asarray(boxes, float).reshape(-1, 4):
        a = max(x2 - x1, 0) * max(y2 - y1, 0)
        pct = 100.0 * a / (h * w)
        regs.append(
            Region(
                (int(x1), int(y1), int(x2 - x1), int(y2 - y1)),
                ((x1 + x2) / 2, (y1 + y2) / 2),
                int(a),
                pct,
                severity(pct, medium, critical) + "_estimate",
            )
        )
    sev = worst(r.severity.removesuffix("_estimate") for r in regs) if regs else "none"
    return FrameLocalization(
        np.zeros((h, w), bool), regs, 0, 0.0, sev + "_estimate" if regs else "none", "box_estimate"
    )


def no_localization() -> FrameLocalization:
    """ResNet: frame label only, severity unknown."""
    return FrameLocalization(np.zeros((0, 0), bool), [], 0, 0.0, "unknown", "none")
