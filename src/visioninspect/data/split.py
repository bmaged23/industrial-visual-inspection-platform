"""Group-disjoint train/val/test allocation."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from visioninspect.data.archive import count_runs

SPLITS = ("train", "val", "test")


def allocate(
    index: pd.DataFrame, fractions: dict[str, float], min_defect_runs: int, seed: int = 42
) -> dict[str, str]:
    """Map every ``group_id`` to a split.

    Few groups contain defects, so every assignment of those is enumerated. Defect-free groups are
    then added largest first to the split furthest below its frame target. Best total wins.
    Hard constraints: validation and test each hold ``min_defect_runs`` runs, and every defect
    class that occurs in at least two groups is present in train. Every texture must also be in
    train, because normal-only models would otherwise flag an unseen texture as a defect.
    """
    stats, texture = {}, {}
    for gid, g in index.groupby("group_id"):
        codes = set(g.loc[g["binary_label"] == 1, "label_code"]) - {1, 2}
        texture[gid] = g["texture"].iloc[0]
        stats[gid] = (len(g), int(g["binary_label"].sum()), count_runs(g), codes)
    target = np.array([fractions[s] for s in SPLITS])
    total = sum(v[0] for v in stats.values())
    total_runs = sum(v[2] for v in stats.values())
    defect = sorted(g for g, v in stats.items() if v[1])
    rng = np.random.default_rng(seed)
    normal = sorted(g for g, v in stats.items() if not v[1])
    rng.shuffle(normal)
    normal.sort(key=lambda g: -stats[g][0])
    shared = {c for c in range(3, 10) if sum(c in stats[g][3] for g in defect) >= 2}

    best = None
    for combo in itertools.product(range(3), repeat=len(defect)):
        frames, runs, train_codes = np.zeros(3), np.zeros(3), set()
        for g, s in zip(defect, combo, strict=True):
            frames[s] += stats[g][0]
            runs[s] += stats[g][2]
            if s == 0:
                train_codes |= stats[g][3]
        if min(runs[1:]) < min_defect_runs or not shared <= train_codes:
            continue
        assign = dict(zip(defect, combo, strict=True))
        for g in normal:
            s = int(np.argmax(target - frames / total))
            if texture[g] not in {texture[k] for k, v in assign.items() if v == 0}:
                s = 0
            assign[g] = s
            frames[s] += stats[g][0]
        if {texture[k] for k, v in assign.items() if v == 0} != set(texture.values()):
            continue
        frame_gap = np.abs(frames / total - target).sum()
        run_gap = np.abs(runs / total_runs - target).sum()
        cost = frame_gap + 0.5 * run_gap
        if best is None or cost < best[0] - 1e-12:
            best = (cost, assign)
    if best is None:
        raise ValueError("no allocation satisfies the split constraints")
    return {g: SPLITS[s] for g, s in best[1].items()}


def assert_disjoint(manifest: pd.DataFrame) -> None:
    per_group = manifest.groupby("group_id")["split"].nunique()
    if (per_group > 1).any():
        raise AssertionError(f"groups in several splits: {list(per_group[per_group > 1].index)}")
    crc = manifest.groupby(["image_crc32", "image_bytes"])["split"].nunique()
    if (crc > 1).any():
        raise AssertionError(f"{int((crc > 1).sum())} byte-identical images cross splits")
