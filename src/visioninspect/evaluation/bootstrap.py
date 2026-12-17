"""Whole-sequence bootstrap confidence intervals (spec page 7).

Adjacent frames are not independent, so resampling is over sequences (or condition groups).
Paired comparisons resample the same groups for both models.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd


def group_bootstrap(
    df: pd.DataFrame,
    metric: Callable[[pd.DataFrame], float | None],
    group_col: str = "sequence_id",
    n: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict:
    groups = df[group_col].unique()
    parts = {g: df[df[group_col] == g] for g in groups}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        pick = rng.choice(groups, len(groups), replace=True)
        v = metric(pd.concat([parts[g] for g in pick], ignore_index=True))
        if v is not None:
            vals.append(v)
    vals = np.array(vals, float)
    point = metric(df)
    return {
        "point": point,
        "low": float(np.quantile(vals, alpha / 2)) if len(vals) else None,
        "high": float(np.quantile(vals, 1 - alpha / 2)) if len(vals) else None,
        "replicates": int(n),
        "valid_replicates": int(len(vals)),
        "effective_groups": int(len(groups)),
        "groups_with_positives": int(df.groupby(group_col)["label"].max().sum())
        if "label" in df
        else None,
    }


def paired_difference(
    a: pd.DataFrame, b: pd.DataFrame, metric, group_col="sequence_id", n=2000, seed=42, alpha=0.05
) -> dict:
    """CI of metric(a) - metric(b) on identical group resamples."""
    groups = np.intersect1d(a[group_col].unique(), b[group_col].unique())
    pa = {g: a[a[group_col] == g] for g in groups}
    pb = {g: b[b[group_col] == g] for g in groups}
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        pick = rng.choice(groups, len(groups), replace=True)
        va = metric(pd.concat([pa[g] for g in pick]))
        vb = metric(pd.concat([pb[g] for g in pick]))
        if va is not None and vb is not None:
            d.append(va - vb)
    d = np.array(d)
    return {
        "point": metric(a) - metric(b),
        "low": float(np.quantile(d, alpha / 2)),
        "high": float(np.quantile(d, 1 - alpha / 2)),
        "effective_groups": len(groups),
    }
