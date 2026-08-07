"""Executable baseline and adaptive systems used by research evaluation."""

from __future__ import annotations

from dataclasses import dataclass, replace
from time import perf_counter_ns

import numpy as np
import psutil

from echostream.config import EchoStreamConfig
from echostream.models.inference import RefinementPredictor, SegmentationPredictor
from echostream.quality.assessment import ImageQualityAssessor
from echostream.quality.uncertainty import estimate_uncertainty
from echostream.streaming.engine import StreamingInferenceEngine
from echostream.types import StreamFrame

SYSTEM_NAMES = (
    "2d_independent",
    "25d_always_full",
    "25d_propagate_reuse",
    "echostream_adaptive",
)


@dataclass(frozen=True)
class SystemCaseOutput:
    """One system's reconstructed volume and detailed per-frame measurements."""

    system: str
    probability: np.ndarray
    mask: np.ndarray
    validity: np.ndarray
    frame_rows: tuple[dict[str, float | int | str | bool], ...]
    peak_memory_mb: float


def _probability_map(values: np.ndarray) -> np.ndarray:
    probability = np.asarray(values, dtype=np.float32)
    while probability.ndim > 2 and probability.shape[0] == 1:
        probability = probability[0]
    if probability.ndim != 2:
        raise ValueError(f"Expected one binary probability map, got {probability.shape}")
    return np.clip(probability, 0.0, 1.0)


def warm_up_predictors(
    baseline: SegmentationPredictor,
    segmentation: SegmentationPredictor,
    refiner: RefinementPredictor,
    sample_window: np.ndarray,
    runs: int,
) -> None:
    """Warm all models without including model loading or warm-up calls in measurements."""
    center = sample_window[sample_window.shape[0] // 2]
    prior = np.full_like(center, 0.5, dtype=np.float32)
    for _ in range(runs):
        baseline.predict(center)
        segmentation.predict(sample_window)
        refiner.predict(center, prior)


def run_independent_system(
    system: str,
    frames: tuple[StreamFrame, ...],
    predictor: SegmentationPredictor,
    config: EchoStreamConfig,
) -> SystemCaseOutput:
    """Run independent 2D or always-full 2.5D prediction on every frame."""
    if system not in {"2d_independent", "25d_always_full"}:
        raise ValueError(f"Unsupported independent system: {system}")
    if not frames:
        raise ValueError("Cannot evaluate an empty stream")
    shape = frames[0].volume_shape
    assert shape is not None
    probability = np.zeros(shape, dtype=np.float32)
    mask = np.zeros(shape, dtype=bool)
    validity = np.ones(shape[0], dtype=bool)
    rows: list[dict[str, float | int | str | bool]] = []
    assessor = ImageQualityAssessor(config.quality)
    previous_image: np.ndarray | None = None
    process = psutil.Process()
    peak_memory = process.memory_info().rss / (1024 * 1024)
    for frame in frames:
        center = (
            frame.observed_center_slice if frame.observed_center_slice is not None else frame.image
        )
        window = frame.observed_window if frame.observed_window is not None else frame.window
        quality_start = perf_counter_ns()
        quality = assessor.assess(center, previous_image)
        quality_ms = (perf_counter_ns() - quality_start) / 1_000_000.0
        model_input = center if system == "2d_independent" else window
        output = predictor.predict(model_input, threshold=config.evaluation.threshold)
        current = _probability_map(output.probabilities)
        probability[frame.index] = current
        mask[frame.index] = current >= config.evaluation.threshold
        uncertainty_start = perf_counter_ns()
        uncertainty = estimate_uncertainty(current, config.evaluation.threshold)
        uncertainty_ms = (perf_counter_ns() - uncertainty_start) / 1_000_000.0
        rows.append(
            {
                "slice_index": frame.index,
                "action": "full",
                "reason": "independent_full_inference",
                "prediction_valid": True,
                "quality_score": quality.score,
                "change_score": quality.difference_from_previous,
                "entropy": uncertainty.mean_entropy,
                "registration_error": 0.0,
                "temporal_disagreement": 0.0,
                "quality_latency_ms": quality_ms,
                "propagation_latency_ms": 0.0,
                "controller_latency_ms": 0.0,
                "segmentation_latency_ms": output.latency_ms,
                "refinement_latency_ms": 0.0,
                "uncertainty_latency_ms": uncertainty_ms,
                "total_latency_ms": output.latency_ms,
                "corruptions_applied": ";".join(frame.applied_corruptions) or "none",
            }
        )
        previous_image = center
        peak_memory = max(peak_memory, process.memory_info().rss / (1024 * 1024))
    return SystemCaseOutput(system, probability, mask, validity, tuple(rows), peak_memory)


def run_streaming_system(
    system: str,
    frames: tuple[StreamFrame, ...],
    segmentation: SegmentationPredictor,
    refiner: RefinementPredictor | None,
    config: EchoStreamConfig,
) -> SystemCaseOutput:
    """Run propagate/reuse or full adaptive inference through the production engine."""
    if system not in {"25d_propagate_reuse", "echostream_adaptive"}:
        raise ValueError(f"Unsupported streaming system: {system}")
    if not frames:
        raise ValueError("Cannot evaluate an empty stream")
    selected_config = config
    selected_refiner = refiner
    if system == "25d_propagate_reuse":
        controller = replace(
            config.controller,
            abstain_quality_threshold=0.0,
            refine_change_threshold=config.controller.full_change_threshold,
            refine_entropy_threshold=config.controller.full_entropy_threshold,
        )
        selected_config = replace(config, controller=controller)
        selected_refiner = None
    engine = StreamingInferenceEngine(segmentation, selected_config, selected_refiner)
    summary = engine.run(frames, save=False)
    assert engine.probability_volume is not None
    assert engine.predicted_mask_volume is not None
    assert engine.prediction_validity_volume is not None
    rows: list[dict[str, float | int | str | bool]] = []
    for result in summary.results:
        temporal = result.temporal_consistency
        rows.append(
            {
                "slice_index": result.frame.index,
                "action": result.decision.action.value,
                "reason": result.decision.reason_code,
                "prediction_valid": result.prediction_valid,
                "quality_score": result.quality.score,
                "change_score": result.decision.change_score,
                "entropy": 0.0 if result.uncertainty is None else result.uncertainty.mean_entropy,
                "registration_error": float(
                    np.nan_to_num(
                        0.0
                        if result.propagation is None
                        else result.propagation.registration_error,
                        nan=1.0,
                        posinf=1.0,
                        neginf=1.0,
                    )
                ),
                "temporal_disagreement": (
                    0.0 if temporal is None else temporal.aggregate_disagreement
                ),
                "quality_latency_ms": result.component_latencies.quality_ms,
                "propagation_latency_ms": result.component_latencies.propagation_ms,
                "controller_latency_ms": result.component_latencies.controller_ms,
                "segmentation_latency_ms": result.component_latencies.segmentation_ms,
                "refinement_latency_ms": result.component_latencies.refinement_ms,
                "uncertainty_latency_ms": result.component_latencies.uncertainty_ms,
                "total_latency_ms": result.component_latencies.total_ms,
                "corruptions_applied": ";".join(result.frame.applied_corruptions) or "none",
            }
        )
    frame_validity = np.all(engine.prediction_validity_volume, axis=(1, 2))
    return SystemCaseOutput(
        system,
        engine.probability_volume.copy(),
        engine.predicted_mask_volume.copy(),
        frame_validity,
        tuple(rows),
        summary.peak_rss_mb,
    )
