"""Deterministic descriptive and bootstrap statistics."""

from __future__ import annotations

import numpy as np


def summary_statistics(
    values: np.ndarray | list[float],
    *,
    bootstrap_samples: int = 200,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Return finite descriptive statistics and a bootstrap mean interval."""
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    if bootstrap_samples < 1:
        raise ValueError("bootstrap_samples must be positive")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    if array.size == 0:
        return {
            name: 0.0
            for name in ("mean", "std", "median", "q25", "q75", "iqr", "ci_lower", "ci_upper")
        }
    rng = np.random.default_rng(seed)
    bootstrap = np.mean(
        rng.choice(array, size=(bootstrap_samples, array.size), replace=True), axis=1
    )
    alpha = (1.0 - confidence) / 2.0
    q25, q75 = np.percentile(array, [25, 75])
    return {
        "mean": float(np.mean(array)),
        "std": float(np.std(array)),
        "median": float(np.median(array)),
        "q25": float(q25),
        "q75": float(q75),
        "iqr": float(q75 - q25),
        "ci_lower": float(np.quantile(bootstrap, alpha)),
        "ci_upper": float(np.quantile(bootstrap, 1.0 - alpha)),
    }


def latency_statistics(values: np.ndarray | list[float]) -> dict[str, float]:
    """Return standard latency summaries and throughput from milliseconds."""
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return {
            name: 0.0
            for name in (
                "mean_latency_ms",
                "median_latency_ms",
                "p90_latency_ms",
                "p95_latency_ms",
                "p99_latency_ms",
                "frames_per_second",
            )
        }
    mean = float(np.mean(array))
    return {
        "mean_latency_ms": mean,
        "median_latency_ms": float(np.median(array)),
        "p90_latency_ms": float(np.percentile(array, 90)),
        "p95_latency_ms": float(np.percentile(array, 95)),
        "p99_latency_ms": float(np.percentile(array, 99)),
        "frames_per_second": 1000.0 / max(mean, 1e-9),
    }
