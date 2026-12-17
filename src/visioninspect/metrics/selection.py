"""Agreed weighted model-selection score (spec page 6)."""

WEIGHTS = {"recall": 0.40, "aupro": 0.30, "precision": 0.20, "speed": 0.10}


def selection_score(
    recall: float, aupro: float | None, precision: float, fps: float, target_fps: float = 30
) -> float | None:
    """None when the model has no native pixel map: it is a baseline, not a zero."""
    if aupro is None:
        return None
    if not all(0 <= v <= 1 for v in (recall, aupro, precision)) or fps < 0:
        raise ValueError("metrics must be in [0, 1] and fps non-negative")
    parts = {
        "recall": recall,
        "aupro": aupro,
        "precision": precision,
        "speed": min(fps / target_fps, 1.0),
    }
    return sum(WEIGHTS[k] * v for k, v in parts.items())
