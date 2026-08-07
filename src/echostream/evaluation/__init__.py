"""Research metrics, four-system evaluation, and local benchmarking."""

from echostream.evaluation.benchmark import benchmark_model, benchmark_refinement_model
from echostream.evaluation.metrics import (
    average_symmetric_surface_distance,
    dice_score,
    foreground_area_error,
    hausdorff_distance_95,
    iou_score,
    per_case_dice,
    per_slice_dice,
    pixel_accuracy,
    precision_score,
    recall_score,
    segmentation_metrics,
    specificity_score,
    surface_dice,
    surface_dice_score,
)
from echostream.evaluation.pareto import identify_pareto_front, pareto_efficient
from echostream.evaluation.reliability import (
    brier_score,
    expected_calibration_error,
    negative_log_likelihood,
    risk_coverage_curve,
)
from echostream.evaluation.statistics import latency_statistics, summary_statistics
from echostream.evaluation.temporal import temporal_metrics

__all__ = [
    "average_symmetric_surface_distance",
    "benchmark_model",
    "benchmark_refinement_model",
    "brier_score",
    "dice_score",
    "expected_calibration_error",
    "foreground_area_error",
    "hausdorff_distance_95",
    "identify_pareto_front",
    "iou_score",
    "latency_statistics",
    "negative_log_likelihood",
    "pareto_efficient",
    "per_case_dice",
    "per_slice_dice",
    "pixel_accuracy",
    "precision_score",
    "recall_score",
    "risk_coverage_curve",
    "segmentation_metrics",
    "specificity_score",
    "summary_statistics",
    "surface_dice",
    "surface_dice_score",
    "temporal_metrics",
]
