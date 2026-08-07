"""Calibration, confidence-error association, and selective-risk metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from echostream.evaluation.metrics import dice_score


@dataclass(frozen=True)
class RiskCoverageCurve:
    """Coverage, risk, and selective-Dice coordinates plus integrated risk."""

    coverage: np.ndarray
    risk: np.ndarray
    selective_dice: np.ndarray
    aurc: float


def _valid_values(
    probability: np.ndarray,
    target: np.ndarray,
    validity: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    probabilities = np.asarray(probability, dtype=np.float64)
    targets = np.asarray(target, dtype=np.float64)
    if probabilities.shape != targets.shape:
        raise ValueError("probability and target shapes must match")
    selector = np.isfinite(probabilities)
    if validity is not None:
        valid = np.asarray(validity, dtype=bool)
        if valid.shape == (probabilities.shape[0],) and probabilities.ndim >= 2:
            valid = np.broadcast_to(
                valid.reshape((-1,) + (1,) * (probabilities.ndim - 1)), probabilities.shape
            )
        if valid.shape != probabilities.shape:
            raise ValueError("validity must match probability or contain one value per frame")
        selector &= valid
    return np.clip(probabilities[selector], 0.0, 1.0), targets[selector]


def calibration_bins(
    probability: np.ndarray,
    target: np.ndarray,
    *,
    bins: int = 10,
    validity: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return bin confidence, empirical accuracy, and sample fraction."""
    if bins < 2:
        raise ValueError("bins must be at least 2")
    probabilities, targets = _valid_values(probability, target, validity)
    if probabilities.size == 0:
        return (np.zeros(bins), np.zeros(bins), np.zeros(bins))
    confidence = np.maximum(probabilities, 1.0 - probabilities)
    correct = ((probabilities >= 0.5) == (targets >= 0.5)).astype(np.float64)
    edges = np.linspace(0.5, 1.0, bins + 1)
    bin_confidence = np.zeros(bins, dtype=np.float64)
    bin_accuracy = np.zeros(bins, dtype=np.float64)
    bin_fraction = np.zeros(bins, dtype=np.float64)
    for index in range(bins):
        selected = (confidence >= edges[index]) & (
            (confidence <= edges[index + 1])
            if index == bins - 1
            else (confidence < edges[index + 1])
        )
        if np.any(selected):
            bin_confidence[index] = float(np.mean(confidence[selected]))
            bin_accuracy[index] = float(np.mean(correct[selected]))
            bin_fraction[index] = float(np.mean(selected))
    return bin_confidence, bin_accuracy, bin_fraction


def expected_calibration_error(
    probability: np.ndarray,
    target: np.ndarray,
    *,
    bins: int = 10,
    validity: np.ndarray | None = None,
) -> float:
    """Return confidence-weighted absolute calibration error."""
    confidence, accuracy, fraction = calibration_bins(
        probability, target, bins=bins, validity=validity
    )
    return float(np.sum(fraction * np.abs(accuracy - confidence)))


def brier_score(
    probability: np.ndarray,
    target: np.ndarray,
    *,
    validity: np.ndarray | None = None,
) -> float:
    """Return mean squared probabilistic error over valid predictions."""
    probabilities, targets = _valid_values(probability, target, validity)
    return float(np.mean((probabilities - targets) ** 2)) if probabilities.size else 0.0


def negative_log_likelihood(
    probability: np.ndarray,
    target: np.ndarray,
    *,
    validity: np.ndarray | None = None,
    epsilon: float = 1e-7,
) -> float:
    """Return finite binary negative log likelihood over valid predictions."""
    probabilities, targets = _valid_values(probability, target, validity)
    if probabilities.size == 0:
        return 0.0
    clipped = np.clip(probabilities, epsilon, 1.0 - epsilon)
    return float(np.mean(-(targets * np.log(clipped) + (1.0 - targets) * np.log1p(-clipped))))


def entropy_error_correlation(
    probability: np.ndarray,
    target: np.ndarray,
    *,
    validity: np.ndarray | None = None,
) -> float:
    """Return Pearson correlation between frame entropy and segmentation error."""
    probabilities = np.asarray(probability, dtype=np.float64)
    targets = np.asarray(target)
    if probabilities.ndim != 3 or targets.shape != probabilities.shape:
        raise ValueError("probability and target must have matching [D,H,W] shapes")
    valid_frames = np.ones(probabilities.shape[0], dtype=bool)
    if validity is not None:
        valid = np.asarray(validity, dtype=bool)
        valid_frames = valid if valid.ndim == 1 else np.all(valid, axis=(1, 2))
    entropy_values: list[float] = []
    error_values: list[float] = []
    for index in np.flatnonzero(valid_frames):
        current = np.clip(probabilities[index], 1e-7, 1.0 - 1e-7)
        entropy = -(current * np.log2(current) + (1.0 - current) * np.log2(1.0 - current))
        entropy_values.append(float(np.mean(entropy)))
        error_values.append(1.0 - dice_score(current, targets[index]))
    if len(entropy_values) < 2 or np.std(entropy_values) == 0 or np.std(error_values) == 0:
        return 0.0
    return float(np.clip(np.corrcoef(entropy_values, error_values)[0, 1], -1.0, 1.0))


def risk_coverage_curve(
    probability: np.ndarray,
    target: np.ndarray,
    *,
    validity: np.ndarray | None = None,
    points: int = 20,
) -> RiskCoverageCurve:
    """Reject low-confidence frames and return risk versus total-frame coverage."""
    if points < 2:
        raise ValueError("points must be at least 2")
    probabilities = np.asarray(probability, dtype=np.float64)
    targets = np.asarray(target)
    if probabilities.ndim != 3 or targets.shape != probabilities.shape:
        raise ValueError("probability and target must have matching [D,H,W] shapes")
    valid_frames = np.all(np.isfinite(probabilities), axis=(1, 2))
    if validity is not None:
        valid = np.asarray(validity, dtype=bool)
        valid_frames &= valid if valid.ndim == 1 else np.all(valid, axis=(1, 2))
    indices = np.flatnonzero(valid_frames)
    if indices.size == 0:
        zeros = np.zeros(points, dtype=np.float64)
        return RiskCoverageCurve(zeros, zeros.copy(), zeros.copy(), 0.0)
    confidences: list[float] = []
    risks: list[float] = []
    for index in indices:
        current = np.clip(probabilities[index], 1e-7, 1.0 - 1e-7)
        entropy = -(current * np.log2(current) + (1.0 - current) * np.log2(1.0 - current))
        confidences.append(1.0 - float(np.mean(entropy)))
        risks.append(1.0 - dice_score(current, targets[index]))
    order = np.argsort(np.asarray(confidences))[::-1]
    ordered_risk = np.asarray(risks)[order]
    accepted_counts = np.unique(
        np.maximum(1, np.ceil(np.linspace(1, len(order), points)).astype(int))
    )
    coverages = accepted_counts.astype(np.float64) / probabilities.shape[0]
    curve_risk = np.asarray([np.mean(ordered_risk[:count]) for count in accepted_counts])
    selective = 1.0 - curve_risk
    if coverages[0] > 0.0:
        integration_coverage = np.concatenate(([0.0], coverages))
        integration_risk = np.concatenate(([curve_risk[0]], curve_risk))
    else:
        integration_coverage, integration_risk = coverages, curve_risk
    aurc = float(np.trapezoid(integration_risk, integration_coverage))
    return RiskCoverageCurve(coverages, curve_risk, selective, aurc)
