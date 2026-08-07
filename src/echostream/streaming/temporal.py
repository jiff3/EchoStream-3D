"""Temporal consistency measurements for adjacent segmentation probability maps."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion

from echostream.types import TemporalConsistencyMetrics


def _centroid(mask: np.ndarray) -> tuple[float, float] | None:
    coordinates = np.argwhere(mask)
    if coordinates.size == 0:
        return None
    center = np.mean(coordinates, axis=0)
    return float(center[0]), float(center[1])


def measure_temporal_consistency(
    probability: np.ndarray,
    propagated_probability: np.ndarray,
    *,
    threshold: float = 0.5,
    sudden_foreground_fraction: float = 0.01,
    slices_since_full: int = 0,
) -> TemporalConsistencyMetrics:
    """Compare a candidate prediction with its propagated prior using cheap spatial metrics."""
    if probability.ndim != 2 or probability.shape != propagated_probability.shape:
        raise ValueError("Temporal probability maps must have matching two-dimensional shapes")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be in [0, 1]")
    if not 0.0 <= sudden_foreground_fraction <= 1.0:
        raise ValueError("sudden_foreground_fraction must be in [0, 1]")
    if slices_since_full < 0:
        raise ValueError("slices_since_full must be non-negative")
    current = np.clip(
        np.nan_to_num(probability.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0),
        0.0,
        1.0,
    )
    propagated = np.clip(
        np.nan_to_num(
            propagated_probability.astype(np.float32),
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        ),
        0.0,
        1.0,
    )
    current_mask = current >= threshold
    propagated_mask = propagated >= threshold
    probability_disagreement = float(np.mean(np.abs(current - propagated)))
    binary_disagreement = float(np.mean(current_mask != propagated_mask))
    current_area = float(np.mean(current_mask))
    propagated_area = float(np.mean(propagated_mask))
    area_change = abs(current_area - propagated_area)
    current_centroid = _centroid(current_mask)
    propagated_centroid = _centroid(propagated_mask)
    if current_centroid is None and propagated_centroid is None:
        centroid_displacement = 0.0
    elif current_centroid is None or propagated_centroid is None:
        centroid_displacement = 1.0
    else:
        diagonal = max(float(np.hypot(*current.shape)), 1.0)
        centroid_displacement = float(
            np.clip(
                np.hypot(
                    current_centroid[0] - propagated_centroid[0],
                    current_centroid[1] - propagated_centroid[1],
                )
                / diagonal,
                0.0,
                1.0,
            )
        )
    current_boundary = binary_dilation(current_mask) ^ binary_erosion(current_mask)
    propagated_boundary = binary_dilation(propagated_mask) ^ binary_erosion(propagated_mask)
    boundary_change = float(np.mean(current_boundary != propagated_boundary))
    sudden_change = (current_area < sudden_foreground_fraction) != (
        propagated_area < sudden_foreground_fraction
    )
    aggregate = float(
        np.mean(
            [
                probability_disagreement,
                binary_disagreement,
                area_change,
                centroid_displacement,
                boundary_change,
                float(sudden_change),
            ]
        )
    )
    return TemporalConsistencyMetrics(
        probability_disagreement=probability_disagreement,
        binary_mask_disagreement=binary_disagreement,
        foreground_area_change=area_change,
        centroid_displacement=centroid_displacement,
        boundary_change=boundary_change,
        sudden_foreground_change=sudden_change,
        slices_since_full=slices_since_full,
        aggregate_disagreement=aggregate,
    )
