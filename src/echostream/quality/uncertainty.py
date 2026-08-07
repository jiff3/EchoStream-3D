"""Normalized predictive uncertainty measurements for binary segmentation."""

from __future__ import annotations

import numpy as np

from echostream.types import UncertaintyMetrics


def binary_entropy(probability: np.ndarray) -> np.ndarray:
    """Return normalized pixelwise Bernoulli entropy in the closed interval [0, 1]."""
    values = np.asarray(probability, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Probability values must be finite")
    if np.any(values < 0.0) or np.any(values > 1.0):
        raise ValueError("Probability values must be in [0, 1]")
    clipped = np.clip(values, 1e-7, 1.0 - 1e-7)
    entropy = -(clipped * np.log2(clipped) + (1.0 - clipped) * np.log2(1.0 - clipped))
    return np.clip(entropy, 0.0, 1.0).astype(np.float32)


def estimate_uncertainty(
    probability: np.ndarray,
    threshold: float = 0.5,
    *,
    high_entropy_threshold: float = 0.75,
    mc_probabilities: np.ndarray | None = None,
) -> UncertaintyMetrics:
    """Summarize deterministic entropy and optional Monte Carlo dropout disagreement."""
    values = np.asarray(probability, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError(f"Expected a 2D probability map, got {values.shape}")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be in [0, 1]")
    if not 0.0 <= high_entropy_threshold <= 1.0:
        raise ValueError("high_entropy_threshold must be in [0, 1]")
    entropy = binary_entropy(values)
    foreground = values >= threshold
    foreground_entropy = (
        float(np.mean(entropy[foreground])) if foreground.any() else float(np.mean(entropy))
    )
    margin = float(np.mean(np.abs(2.0 * values.astype(np.float64) - 1.0)))
    mc_variance: float | None = None
    disagreement: float | None = None
    if mc_probabilities is not None:
        samples = np.asarray(mc_probabilities, dtype=np.float32)
        if samples.ndim == 4 and samples.shape[1] == 1:
            samples = samples[:, 0]
        if samples.ndim != 3 or samples.shape[1:] != values.shape:
            raise ValueError("MC probabilities must have shape [samples, H, W]")
        if samples.shape[0] < 2:
            raise ValueError("At least two MC probability samples are required")
        if not np.isfinite(samples).all() or np.any(samples < 0.0) or np.any(samples > 1.0):
            raise ValueError("MC probability samples must be finite and in [0, 1]")
        mc_mean = np.mean(samples, axis=0)
        mc_variance = float(np.mean(np.var(samples, axis=0)))
        disagreement = float(np.mean(np.abs(values - mc_mean)))
    return UncertaintyMetrics(
        mean_entropy=float(np.mean(entropy)),
        foreground_entropy=foreground_entropy,
        confidence=float(0.5 + 0.5 * margin),
        high_entropy_fraction=float(np.mean(entropy >= high_entropy_threshold)),
        confidence_margin=margin,
        mc_variance=mc_variance,
        deterministic_mc_disagreement=disagreement,
        pixelwise_entropy=entropy,
    )
