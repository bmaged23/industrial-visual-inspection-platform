"""Leaderboard, quality gates and the weighted ranking (spec M4.3, M4.5, page 10)."""

from __future__ import annotations

import pandas as pd

from visioninspect.metrics.selection import selection_score

ELIGIBLE = {"unet", "patchcore", "padim", "efficient_ad"}  # native continuous pixel maps


def quality_gates(row: dict, gates: dict) -> dict[str, bool | None]:
    r = gates["release"]

    def ge(v, t):
        return None if v is None else v >= t

    def le(v, t):
        return None if v is None else v <= t

    return {
        "event_recall": ge(row.get("event_recall"), r["event_recall_min"]),
        "aupro_5": ge(row.get("aupro_5"), r["aupro_5_min"]),
        "event_precision": ge(row.get("event_precision"), r["event_precision_min"]),
        "false_events_per_min": le(
            row.get("false_events_per_minute"), r["false_events_per_min_max"]
        ),
    }


def rank(rows: list[dict], gates: dict, target_fps: float = 30) -> pd.DataFrame:
    """Score eligible models with event metrics; baselines keep score None (never zero).

    Tie-break: recall, AUPRO, precision, then lower latency.
    """
    out = []
    for row in rows:
        r = dict(row)
        eligible = r["model"] in ELIGIBLE and r.get("aupro_5") is not None
        r["eligible"] = eligible
        r["score"] = (
            selection_score(
                r["event_recall"],
                r["aupro_5"],
                r["event_precision"],
                r.get("fps") or 0.0,
                target_fps,
            )
            if eligible
            and r.get("event_recall") is not None
            and r.get("event_precision") is not None
            else None
        )
        g = quality_gates(r, gates)
        r["gates_passed"] = all(v is True for v in g.values())
        r.update({f"gate_{k}": v for k, v in g.items()})
        out.append(r)
    df = pd.DataFrame(out)
    df["_lat"] = -df.get("p95_latency_ms", pd.Series([None] * len(df))).fillna(1e9)
    df = df.sort_values(
        ["score", "event_recall", "aupro_5", "event_precision", "_lat"],
        ascending=False,
        na_position="last",
    ).drop(columns="_lat")
    df["rank"] = range(1, len(df) + 1)
    return df.reset_index(drop=True)


def top_candidates(board: pd.DataFrame, k: int = 3) -> pd.DataFrame:
    """Top k eligible models. Those failing gates are marked research candidates."""
    c = board[board["eligible"] & board["score"].notna()].head(k).copy()
    c["status"] = c["gates_passed"].map({True: "candidate", False: "research_candidate"})
    return c
