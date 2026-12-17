"""CSV label codes, as defined in the TSFabrics paper (10.1038/s41597-026-06748-9)."""

LABELS = {
    1: "normal",
    2: "normal_cutline",
    3: "dropped_stitch",
    4: "hole",
    5: "missed_stitch",
    6: "fiber_lint",
    7: "oil_stain",
    8: "distortion",
    9: "color_deviation",
}
DEFECT_CODES = frozenset(range(3, 10))
