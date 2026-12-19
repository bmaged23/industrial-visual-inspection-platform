"""Deterministic corruptions for robustness tests (spec page 8, M5.1).

All operate on uint8 grayscale, clip to [0, 255], and never change pixel geometry, so labels
and masks are preserved. Motion blur uses one direction per sequence (seeded by sequence id)
with an optional second direction for sensitivity. Noise is reproducible from
(seed, sequence, frame).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import cv2
import numpy as np

LEVELS = {
    "brightness_dark": {"mild": 0.85, "moderate": 0.70, "severe": 0.50},
    "brightness_bright": {"mild": 1.15, "moderate": 1.30, "severe": 1.50},
    "motion_blur": {"mild": 5, "moderate": 11, "severe": 21},
    "gaussian_noise": {"mild": 5, "moderate": 15, "severe": 30},
    "contrast": {"mild": 0.85, "moderate": 0.70, "severe": 0.50},
}


def _seed(*parts) -> int:
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "little")


def brightness(img, factor):
    return np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def contrast(img, factor):
    f = img.astype(np.float32)
    return np.clip((f - f.mean()) * factor + f.mean(), 0, 255).astype(np.uint8)


def motion_kernel(size: int, angle_deg: float) -> np.ndarray:
    k = np.zeros((size, size), np.float32)
    k[size // 2, :] = 1
    rot = cv2.getRotationMatrix2D((size / 2 - 0.5, size / 2 - 0.5), angle_deg, 1.0)
    k = cv2.warpAffine(k, rot, (size, size))
    return k / k.sum()


def motion_blur(img, size, angle_deg):
    return cv2.filter2D(img, -1, motion_kernel(int(size), angle_deg), borderType=cv2.BORDER_REFLECT)


def gaussian_noise(img, sigma, rng):
    return np.clip(img.astype(np.float32) + rng.normal(0, sigma, img.shape), 0, 255).astype(
        np.uint8
    )


@dataclass(frozen=True)
class Corruption:
    name: str
    level: str
    seed: int = 2026
    second_direction: bool = False

    @property
    def value(self):
        return LEVELS[self.name][self.level]

    def blur_angle(self, sequence_id: str) -> float:
        a = float(_seed(self.seed, sequence_id, "angle") % 180)
        return (a + 90) % 180 if self.second_direction else a

    def apply(self, img: np.ndarray, sequence_id: str = "", frame_index: int = 0) -> np.ndarray:
        if self.name.startswith("brightness"):
            return brightness(img, self.value)
        if self.name == "contrast":
            return contrast(img, self.value)
        if self.name == "motion_blur":
            return motion_blur(img, self.value, self.blur_angle(sequence_id))
        if self.name == "gaussian_noise":
            rng = np.random.default_rng(_seed(self.seed, sequence_id, frame_index))
            return gaussian_noise(img, self.value, rng)
        raise ValueError(self.name)

    def params(self, sequence_id: str = "") -> dict:
        p = {"name": self.name, "level": self.level, "value": self.value, "seed": self.seed}
        if self.name == "motion_blur":
            p["angle_deg"] = self.blur_angle(sequence_id)
        return p


def all_conditions(seed: int = 2026, include_second_blur: bool = True) -> list[Corruption]:
    out = [Corruption(n, lv, seed) for n in LEVELS for lv in LEVELS[n]]
    if include_second_blur:
        out += [Corruption("motion_blur", lv, seed, True) for lv in LEVELS["motion_blur"]]
    return out


def degradation_pp(clean: float | None, corrupted: float | None) -> float | None:
    """Percentage points lost: 0.98 -> 0.94 is 4.0."""
    if clean is None or corrupted is None:
        return None
    return 100.0 * (clean - corrupted)


def moderate_gates(clean: dict, corrupted: dict, gates: dict) -> dict:
    g = gates["moderate_corruption"]
    r_drop = degradation_pp(clean.get("event_recall"), corrupted.get("event_recall"))
    a_drop = degradation_pp(clean.get("aupro_5"), corrupted.get("aupro_5"))
    rec = corrupted.get("event_recall")
    return {
        "event_recall": None if rec is None else rec >= g["event_recall_min"],
        "recall_drop": None if r_drop is None else r_drop <= 100 * g["recall_drop_max"],
        "aupro_drop": None if a_drop is None else a_drop <= 100 * g["aupro_drop_max"],
        "recall_drop_pp": r_drop,
        "aupro_drop_pp": a_drop,
    }
