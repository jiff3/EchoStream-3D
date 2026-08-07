"""Segmentation metric edge-case tests."""

import numpy as np

from echostream.evaluation.metrics import (
    dice_score,
    foreground_area_error,
    per_case_dice,
    per_slice_dice,
    segmentation_metrics,
)


def test_empty_masks_are_perfect() -> None:
    """Matching empty masks receive a Dice score of one."""
    empty = np.zeros((8, 8), dtype=bool)
    assert dice_score(empty, empty) == 1.0


def test_disjoint_masks_have_zero_overlap() -> None:
    """Disjoint foregrounds have near-zero Dice and IoU."""
    first = np.zeros((8, 8), dtype=bool)
    second = np.zeros_like(first)
    first[:2, :2] = True
    second[-2:, -2:] = True
    metrics = segmentation_metrics(first, second)
    assert metrics["dice"] < 1e-6
    assert metrics["iou"] == 0.0


def test_probability_and_logit_thresholds() -> None:
    """Metrics threshold probabilities and logits consistently."""
    target = np.array([[0, 1], [1, 0]], dtype=np.uint8)
    probability = np.array([[0.1, 0.9], [0.8, 0.2]], dtype=np.float32)
    logits = np.log(probability / (1.0 - probability))
    assert dice_score(probability, target, threshold=0.5) == 1.0
    assert dice_score(logits, target, threshold=0.5, from_logits=True) == 1.0
    assert foreground_area_error(probability, target) == 0.0


def test_per_slice_and_per_case_dice() -> None:
    """Slice and case aggregations preserve the requested grouping."""
    targets = [np.eye(4, dtype=np.uint8), np.eye(4, dtype=np.uint8)]
    predictions = [item.astype(np.float32) for item in targets]
    assert per_slice_dice(np.stack(predictions), np.stack(targets)) == [1.0, 1.0]
    scores = per_case_dice(predictions, targets, ["case-a", "case-a"])
    assert scores == {"case-a": 1.0}
