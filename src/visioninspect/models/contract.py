"""Shared model output contract (spec page 4).

Every model returns the same record. Missing outputs are ``None``. ``image_score`` is the raw
score; it is a probability only when ``score_is_probability`` is true (supervised sigmoid
outputs). Uncalibrated anomaly scores must never be labelled probabilities.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np


@dataclass
class Prediction:
    model_version: str
    frame_id: str
    image_score: float
    image_label: int | None = None
    score_is_probability: bool = False
    pixel_map: np.ndarray | None = None  # continuous, original 800 x 640 coordinates
    binary_mask: np.ndarray | None = None
    boxes: list[dict] = field(default_factory=list)  # x1, y1, x2, y2, score, source
    timing_ms: dict[str, float] = field(default_factory=dict)

    def to_json(self, include_arrays: bool = False) -> dict:
        d = asdict(self)
        for k in ("pixel_map", "binary_mask"):
            v = d[k]
            if v is None:
                continue
            d[k] = v.tolist() if include_arrays else {"shape": list(v.shape), "dtype": str(v.dtype)}
        return d
