"""Multi-objective Pareto-front identification."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def pareto_efficient(
    frame: pd.DataFrame,
    *,
    maximize: Sequence[str] = ("mean_dice",),
    minimize: Sequence[str] = (
        "p95_latency_ms",
        "full_inference_rate",
        "abstention_rate",
        "peak_memory_mb",
    ),
) -> np.ndarray:
    """Return a boolean mask for rows not dominated across all objectives."""
    missing = [column for column in (*maximize, *minimize) if column not in frame]
    if missing:
        raise ValueError(f"Missing Pareto columns: {', '.join(missing)}")
    if frame.empty:
        return np.zeros(0, dtype=bool)
    values = frame.loc[:, [*maximize, *minimize]].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Pareto objectives must be finite")
    efficient = np.ones(len(frame), dtype=bool)
    maximize_count = len(maximize)
    for index, candidate in enumerate(values):
        for other_index, other in enumerate(values):
            if index == other_index:
                continue
            no_worse = bool(
                np.all(other[:maximize_count] >= candidate[:maximize_count])
                and np.all(other[maximize_count:] <= candidate[maximize_count:])
            )
            strictly_better = bool(
                np.any(other[:maximize_count] > candidate[:maximize_count])
                or np.any(other[maximize_count:] < candidate[maximize_count:])
            )
            if no_worse and strictly_better:
                efficient[index] = False
                break
    return efficient


def identify_pareto_front(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a sorted copy containing only Pareto-efficient configurations."""
    selected = frame.loc[pareto_efficient(frame)].copy()
    return selected.sort_values(["mean_dice", "p95_latency_ms"], ascending=[False, True])
