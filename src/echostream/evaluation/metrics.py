"""Probability/logit-aware binary and multiclass segmentation metrics."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt


def _sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values.astype(np.float64), -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _labels(
    prediction: np.ndarray,
    target: np.ndarray,
    threshold: float,
    from_logits: bool,
    num_classes: int | None,
) -> tuple[np.ndarray, np.ndarray, int]:
    predicted_values = np.asarray(prediction)
    expected = np.asarray(target)
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be in [0, 1]")
    inferred_classes = num_classes or 1
    if num_classes is None and predicted_values.ndim == expected.ndim + 1:
        channel_axis = 1 if predicted_values.ndim >= 4 else 0
        if predicted_values.shape[channel_axis] > 1:
            inferred_classes = int(predicted_values.shape[channel_axis])
    if inferred_classes > 1:
        if predicted_values.ndim == expected.ndim + 1:
            channel_axis = 1 if predicted_values.ndim >= 4 else 0
            predicted_labels = np.argmax(predicted_values, axis=channel_axis)
        else:
            predicted_labels = predicted_values
        expected_labels = (
            np.squeeze(expected, axis=1)
            if expected.ndim >= 4 and expected.shape[1] == 1
            else expected
        )
        if predicted_labels.shape != expected_labels.shape:
            raise ValueError("prediction and target shapes are incompatible")
        return predicted_labels.astype(np.int64), expected_labels.astype(np.int64), inferred_classes
    while predicted_values.ndim > expected.ndim and 1 in predicted_values.shape:
        predicted_values = np.squeeze(
            predicted_values,
            axis=next(index for index, size in enumerate(predicted_values.shape) if size == 1),
        )
    while expected.ndim > predicted_values.ndim and 1 in expected.shape:
        expected = np.squeeze(
            expected, axis=next(index for index, size in enumerate(expected.shape) if size == 1)
        )
    if predicted_values.shape != expected.shape:
        raise ValueError("prediction and target shapes must match")
    if predicted_values.dtype == np.bool_:
        predicted_labels = predicted_values
    else:
        probabilities = _sigmoid(predicted_values) if from_logits else predicted_values
        predicted_labels = probabilities >= threshold
    return predicted_labels.astype(np.int64), (expected > 0).astype(np.int64), 2


def _ratio(numerator: float, denominator: float, empty: float = 1.0) -> float:
    return empty if denominator == 0 else numerator / denominator


def _class_metrics(predicted: np.ndarray, expected: np.ndarray, label: int) -> dict[str, float]:
    predicted_positive = predicted == label
    expected_positive = expected == label
    tp = int(np.logical_and(predicted_positive, expected_positive).sum())
    tn = int(np.logical_and(~predicted_positive, ~expected_positive).sum())
    fp = int(np.logical_and(predicted_positive, ~expected_positive).sum())
    fn = int(np.logical_and(~predicted_positive, expected_positive).sum())
    return {
        "dice": _ratio(2 * tp, 2 * tp + fp + fn),
        "iou": _ratio(tp, tp + fp + fn),
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "specificity": _ratio(tn, tn + fp),
    }


def segmentation_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    *,
    threshold: float = 0.5,
    from_logits: bool = False,
    num_classes: int | None = None,
) -> dict[str, float]:
    """Compute Dice, IoU, precision, recall, specificity, and pixel accuracy."""
    predicted, expected, classes = _labels(
        prediction,
        target,
        threshold,
        from_logits,
        num_classes,
    )
    labels = range(classes) if classes > 2 else (1,)
    class_values = [_class_metrics(predicted, expected, label) for label in labels]
    result = {
        name: float(np.mean([values[name] for values in class_values]))
        for name in ("dice", "iou", "precision", "recall", "specificity")
    }
    result["accuracy"] = float(np.mean(predicted == expected))
    result["foreground_area_error"] = foreground_area_error(
        predicted,
        expected,
        threshold=threshold,
        from_logits=False,
        num_classes=classes,
    )
    return result


def dice_score(
    prediction: np.ndarray,
    target: np.ndarray,
    epsilon: float = 1e-7,
    *,
    threshold: float = 0.5,
    from_logits: bool = False,
    num_classes: int | None = None,
) -> float:
    """Return thresholded Dice from labels, probabilities, or logits."""
    del epsilon
    return segmentation_metrics(
        prediction,
        target,
        threshold=threshold,
        from_logits=from_logits,
        num_classes=num_classes,
    )["dice"]


def iou_score(
    prediction: np.ndarray,
    target: np.ndarray,
    *,
    threshold: float = 0.5,
    from_logits: bool = False,
) -> float:
    """Return intersection-over-union for binary probabilities or logits."""
    return segmentation_metrics(prediction, target, threshold=threshold, from_logits=from_logits)[
        "iou"
    ]


def precision_score(
    prediction: np.ndarray,
    target: np.ndarray,
    *,
    threshold: float = 0.5,
    from_logits: bool = False,
) -> float:
    """Return binary positive predictive value."""
    return segmentation_metrics(prediction, target, threshold=threshold, from_logits=from_logits)[
        "precision"
    ]


def recall_score(
    prediction: np.ndarray,
    target: np.ndarray,
    *,
    threshold: float = 0.5,
    from_logits: bool = False,
) -> float:
    """Return binary foreground recall."""
    return segmentation_metrics(prediction, target, threshold=threshold, from_logits=from_logits)[
        "recall"
    ]


def specificity_score(
    prediction: np.ndarray,
    target: np.ndarray,
    *,
    threshold: float = 0.5,
    from_logits: bool = False,
) -> float:
    """Return binary background recall."""
    return segmentation_metrics(prediction, target, threshold=threshold, from_logits=from_logits)[
        "specificity"
    ]


def pixel_accuracy(
    prediction: np.ndarray,
    target: np.ndarray,
    *,
    threshold: float = 0.5,
    from_logits: bool = False,
) -> float:
    """Return the fraction of pixels assigned the correct label."""
    return segmentation_metrics(prediction, target, threshold=threshold, from_logits=from_logits)[
        "accuracy"
    ]


def foreground_area_error(
    prediction: np.ndarray,
    target: np.ndarray,
    *,
    threshold: float = 0.5,
    from_logits: bool = False,
    num_classes: int | None = None,
) -> float:
    """Return absolute foreground-area error normalized by reference foreground."""
    predicted, expected, _ = _labels(
        prediction,
        target,
        threshold,
        from_logits,
        num_classes,
    )
    predicted_area = int(np.count_nonzero(predicted > 0))
    expected_area = int(np.count_nonzero(expected > 0))
    return abs(predicted_area - expected_area) / max(expected_area, 1)


def per_slice_dice(
    prediction: np.ndarray,
    target: np.ndarray,
    *,
    threshold: float = 0.5,
    from_logits: bool = False,
) -> list[float]:
    """Return Dice independently for each leading-axis slice."""
    if prediction.shape[0] != target.shape[0]:
        raise ValueError("prediction and target must contain the same number of slices")
    return [
        dice_score(item, expected, threshold=threshold, from_logits=from_logits)
        for item, expected in zip(prediction, target, strict=True)
    ]


def per_case_dice(
    predictions: Sequence[np.ndarray],
    targets: Sequence[np.ndarray],
    case_ids: Sequence[str],
    *,
    threshold: float = 0.5,
    from_logits: bool = False,
) -> dict[str, float]:
    """Aggregate slices by case ID and return one volumetric Dice per case."""
    if not (len(predictions) == len(targets) == len(case_ids)):
        raise ValueError("predictions, targets, and case_ids must have equal lengths")
    grouped_predictions: dict[str, list[np.ndarray]] = defaultdict(list)
    grouped_targets: dict[str, list[np.ndarray]] = defaultdict(list)
    for prediction, target, case_id in zip(predictions, targets, case_ids, strict=True):
        grouped_predictions[case_id].append(prediction)
        grouped_targets[case_id].append(target)
    return {
        case_id: dice_score(
            np.stack(grouped_predictions[case_id]),
            np.stack(grouped_targets[case_id]),
            threshold=threshold,
            from_logits=from_logits,
        )
        for case_id in grouped_predictions
    }


def binary_labels(
    prediction: np.ndarray,
    target: np.ndarray,
    *,
    threshold: float = 0.5,
    from_logits: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return shape-checked binary prediction and target arrays."""
    predicted, expected, _ = _labels(
        prediction,
        target,
        threshold,
        from_logits,
        num_classes=1,
    )
    return predicted.astype(bool), expected.astype(bool)


def _maximum_distance(shape: tuple[int, ...], spacing: tuple[float, ...]) -> float:
    return float(np.linalg.norm(np.asarray(shape, dtype=np.float64) * np.asarray(spacing)))


def _surface(mask: np.ndarray) -> np.ndarray:
    if not np.any(mask):
        return np.zeros_like(mask, dtype=bool)
    structure = np.ones((3,) * mask.ndim, dtype=bool)
    eroded = np.asarray(binary_erosion(mask, structure=structure, border_value=0), dtype=bool)
    surface: np.ndarray = np.logical_and(mask, ~eroded)
    return surface


def surface_distances(
    prediction: np.ndarray,
    target: np.ndarray,
    *,
    threshold: float = 0.5,
    from_logits: bool = False,
    spacing: Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return directed surface distances with finite empty-mask conventions.

    Two empty masks have zero distance. When exactly one mask is empty, a
    conservative finite image-diagonal distance is returned in each direction.
    """
    predicted, expected = binary_labels(
        prediction,
        target,
        threshold=threshold,
        from_logits=from_logits,
    )
    selected_spacing = tuple(float(value) for value in (spacing or (1.0,) * predicted.ndim))
    if len(selected_spacing) != predicted.ndim or any(value <= 0 for value in selected_spacing):
        raise ValueError("spacing must contain one positive value per array dimension")
    predicted_any, expected_any = bool(np.any(predicted)), bool(np.any(expected))
    if not predicted_any and not expected_any:
        zeros = np.zeros(1, dtype=np.float64)
        return zeros, zeros.copy()
    if not predicted_any or not expected_any:
        penalty = _maximum_distance(predicted.shape, selected_spacing)
        values = np.asarray([penalty], dtype=np.float64)
        return values, values.copy()
    predicted_surface = _surface(predicted)
    expected_surface = _surface(expected)
    distance_to_expected = distance_transform_edt(~expected_surface, sampling=selected_spacing)
    distance_to_predicted = distance_transform_edt(~predicted_surface, sampling=selected_spacing)
    return (
        np.asarray(distance_to_expected[predicted_surface], dtype=np.float64),
        np.asarray(distance_to_predicted[expected_surface], dtype=np.float64),
    )


def hausdorff_distance_95(
    prediction: np.ndarray,
    target: np.ndarray,
    *,
    threshold: float = 0.5,
    from_logits: bool = False,
    spacing: Sequence[float] | None = None,
) -> float:
    """Return the symmetric 95th-percentile Hausdorff distance."""
    forward, reverse = surface_distances(
        prediction,
        target,
        threshold=threshold,
        from_logits=from_logits,
        spacing=spacing,
    )
    return float(np.percentile(np.concatenate((forward, reverse)), 95))


def average_symmetric_surface_distance(
    prediction: np.ndarray,
    target: np.ndarray,
    *,
    threshold: float = 0.5,
    from_logits: bool = False,
    spacing: Sequence[float] | None = None,
) -> float:
    """Return the mean of both directed surface-distance distributions."""
    forward, reverse = surface_distances(
        prediction,
        target,
        threshold=threshold,
        from_logits=from_logits,
        spacing=spacing,
    )
    return float((np.mean(forward) + np.mean(reverse)) / 2.0)


def surface_dice_score(
    prediction: np.ndarray,
    target: np.ndarray,
    *,
    tolerance: float = 2.0,
    threshold: float = 0.5,
    from_logits: bool = False,
    spacing: Sequence[float] | None = None,
) -> float:
    """Return symmetric surface Dice within the supplied physical tolerance."""
    if tolerance < 0:
        raise ValueError("tolerance must be non-negative")
    predicted, expected = binary_labels(
        prediction,
        target,
        threshold=threshold,
        from_logits=from_logits,
    )
    if not np.any(predicted) and not np.any(expected):
        return 1.0
    if not np.any(predicted) or not np.any(expected):
        return 0.0
    forward, reverse = surface_distances(
        predicted,
        expected,
        threshold=0.5,
        from_logits=False,
        spacing=spacing,
    )
    within = np.count_nonzero(forward <= tolerance) + np.count_nonzero(reverse <= tolerance)
    return float(within / (forward.size + reverse.size))


def surface_dice(
    prediction: np.ndarray,
    target: np.ndarray,
    *,
    tolerance: float = 2.0,
    threshold: float = 0.5,
    from_logits: bool = False,
    spacing: Sequence[float] | None = None,
) -> float:
    """Return surface Dice; concise alias for :func:`surface_dice_score`."""
    return surface_dice_score(
        prediction,
        target,
        tolerance=tolerance,
        threshold=threshold,
        from_logits=from_logits,
        spacing=spacing,
    )
