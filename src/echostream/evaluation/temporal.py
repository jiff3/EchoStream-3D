"""Temporal stability metrics for reconstructed streaming volumes."""

from __future__ import annotations

import numpy as np


def _centroid(mask: np.ndarray) -> np.ndarray | None:
    coordinates = np.argwhere(mask)
    return None if coordinates.size == 0 else np.mean(coordinates, axis=0)


def temporal_metrics(
    probability: np.ndarray,
    mask: np.ndarray,
    validity: np.ndarray,
    *,
    ground_truth: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute finite volume-level temporal metrics over adjacent valid frames."""
    probabilities = np.asarray(probability, dtype=np.float32)
    masks = np.asarray(mask, dtype=bool)
    valid = np.asarray(validity, dtype=bool)
    if probabilities.ndim != 3 or masks.shape != probabilities.shape:
        raise ValueError("probability and mask must have matching [D,H,W] shapes")
    if valid.shape not in {(probabilities.shape[0],), probabilities.shape}:
        raise ValueError("validity must have shape [D] or [D,H,W]")
    valid_frames = valid if valid.ndim == 1 else np.all(valid, axis=(1, 2))
    target = None if ground_truth is None else np.asarray(ground_truth, dtype=bool)
    if target is not None and target.shape != masks.shape:
        raise ValueError("ground_truth must match the reconstructed volume shape")

    probability_differences: list[float] = []
    binary_differences: list[float] = []
    area_differences: list[float] = []
    centroid_displacements: list[float] = []
    conditioned_consistency: list[float] = []
    sudden_changes = 0
    diagonal = max(float(np.hypot(masks.shape[1], masks.shape[2])), 1.0)
    pixel_count = masks.shape[1] * masks.shape[2]
    for index in range(1, masks.shape[0]):
        if not (valid_frames[index - 1] and valid_frames[index]):
            continue
        previous_probability = np.nan_to_num(probabilities[index - 1], nan=0.0)
        current_probability = np.nan_to_num(probabilities[index], nan=0.0)
        previous_mask, current_mask = masks[index - 1], masks[index]
        probability_differences.append(
            float(np.mean(np.abs(current_probability - previous_probability)))
        )
        binary_change = float(np.mean(current_mask != previous_mask))
        binary_differences.append(binary_change)
        previous_area, current_area = int(previous_mask.sum()), int(current_mask.sum())
        area_differences.append(abs(current_area - previous_area) / max(pixel_count, 1))
        previous_centroid, current_centroid = _centroid(previous_mask), _centroid(current_mask)
        if previous_centroid is None and current_centroid is None:
            centroid_displacements.append(0.0)
        elif previous_centroid is None or current_centroid is None:
            centroid_displacements.append(1.0)
            sudden_changes += 1
        else:
            centroid_displacements.append(
                float(np.linalg.norm(current_centroid - previous_centroid) / diagonal)
            )
        if (previous_area == 0) != (current_area == 0):
            sudden_changes += int(previous_centroid is not None and current_centroid is not None)
        if target is not None:
            ground_truth_change = float(np.mean(target[index] != target[index - 1]))
            conditioned_consistency.append(1.0 - abs(binary_change - ground_truth_change))

    def mean_or_zero(values: list[float]) -> float:
        return float(np.mean(values)) if values else 0.0

    areas = np.asarray(
        [
            np.count_nonzero(masks[index]) / max(pixel_count, 1)
            for index in np.flatnonzero(valid_frames)
        ]
    )
    foreground_volume_variation = (
        float(np.std(areas) / max(float(np.mean(areas)), 1.0 / max(pixel_count, 1)))
        if areas.size
        else 0.0
    )
    return {
        "consecutive_probability_difference": mean_or_zero(probability_differences),
        "consecutive_binary_difference": mean_or_zero(binary_differences),
        "foreground_volume_variation": foreground_volume_variation,
        "centroid_displacement": mean_or_zero(centroid_displacements),
        "mask_flicker_score": mean_or_zero(binary_differences),
        "invalid_frame_rate": float(1.0 - np.mean(valid_frames)) if valid_frames.size else 0.0,
        "sudden_foreground_change_count": float(sudden_changes),
        "ground_truth_conditioned_consistency": mean_or_zero(conditioned_consistency),
    }
