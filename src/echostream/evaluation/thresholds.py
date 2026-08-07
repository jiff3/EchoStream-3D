"""Cached counterfactual controller sweeps and Pareto-ready summaries."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import product
from time import perf_counter_ns

import numpy as np

from echostream.config import AdaptiveControllerSettings, EchoStreamConfig
from echostream.evaluation.metrics import dice_score
from echostream.models.inference import RefinementPredictor
from echostream.quality.assessment import ImageQualityAssessor
from echostream.quality.uncertainty import estimate_uncertainty
from echostream.streaming.controller import AdaptiveController
from echostream.streaming.propagation import PhaseCorrelationPropagator
from echostream.streaming.temporal import measure_temporal_consistency
from echostream.types import QualityMetrics, StreamAction, StreamFrame


@dataclass(frozen=True)
class SweepConfiguration:
    """One controller threshold vector and refresh interval."""

    controller: AdaptiveControllerSettings
    max_steps_since_full: int


@dataclass(frozen=True)
class CachedThresholdFrame:
    """Model-independent signals and once-computed candidate predictions for a frame."""

    frame: StreamFrame
    quality: QualityMetrics
    full_probability: np.ndarray
    propagated_probability: np.ndarray | None
    refined_probability: np.ndarray | None
    change_score: float
    entropy_score: float
    temporal_disagreement: float
    registration_valid: bool
    registration_error: float
    full_latency_ms: float
    refine_latency_ms: float
    reuse_latency_ms: float
    quality_latency_ms: float


def generate_sweep_configurations(config: EchoStreamConfig) -> tuple[SweepConfiguration, ...]:
    """Generate deterministic one-factor coverage followed by bounded Cartesian settings."""
    evaluation = config.evaluation
    base = SweepConfiguration(config.controller, config.stream.max_steps_since_full)
    options: list[SweepConfiguration] = [base]
    controller_fields: tuple[tuple[str, tuple[float, ...]], ...] = (
        ("full_change_threshold", evaluation.sweep_full_change_thresholds),
        ("refine_change_threshold", evaluation.sweep_refine_change_thresholds),
        ("full_entropy_threshold", evaluation.sweep_full_entropy_thresholds),
        ("refine_entropy_threshold", evaluation.sweep_refine_entropy_thresholds),
        ("abstain_quality_threshold", evaluation.sweep_abstain_quality_thresholds),
    )
    for name, values in controller_fields:
        for value in values:
            settings = replace(config.controller, **{name: value})
            if (
                settings.refine_change_threshold <= settings.full_change_threshold
                and settings.refine_entropy_threshold <= settings.full_entropy_threshold
            ):
                options.append(SweepConfiguration(settings, config.stream.max_steps_since_full))
    options.extend(
        SweepConfiguration(config.controller, value)
        for value in evaluation.sweep_max_steps_since_full
    )
    relaxed_controller = replace(
        config.controller,
        full_change_threshold=max(evaluation.sweep_full_change_thresholds),
        refine_change_threshold=min(
            max(evaluation.sweep_refine_change_thresholds),
            max(evaluation.sweep_full_change_thresholds),
        ),
        full_entropy_threshold=max(evaluation.sweep_full_entropy_thresholds),
        refine_entropy_threshold=min(
            max(evaluation.sweep_refine_entropy_thresholds),
            max(evaluation.sweep_full_entropy_thresholds),
        ),
        abstain_quality_threshold=min(evaluation.sweep_abstain_quality_thresholds),
    )
    options.append(
        SweepConfiguration(relaxed_controller, max(evaluation.sweep_max_steps_since_full))
    )
    combinations = product(
        evaluation.sweep_full_change_thresholds,
        evaluation.sweep_refine_change_thresholds,
        evaluation.sweep_full_entropy_thresholds,
        evaluation.sweep_refine_entropy_thresholds,
        evaluation.sweep_max_steps_since_full,
        evaluation.sweep_abstain_quality_thresholds,
    )
    for (
        full_change,
        refine_change,
        full_entropy,
        refine_entropy,
        max_steps,
        abstain,
    ) in combinations:
        if refine_change > full_change or refine_entropy > full_entropy:
            continue
        options.append(
            SweepConfiguration(
                replace(
                    config.controller,
                    full_change_threshold=full_change,
                    refine_change_threshold=refine_change,
                    full_entropy_threshold=full_entropy,
                    refine_entropy_threshold=refine_entropy,
                    abstain_quality_threshold=abstain,
                ),
                max_steps,
            )
        )
    unique: list[SweepConfiguration] = []
    seen: set[SweepConfiguration] = set()
    for option in options:
        if option not in seen:
            unique.append(option)
            seen.add(option)
        if len(unique) >= evaluation.threshold_sweep_max_configs:
            break
    return tuple(unique)


def cache_threshold_candidates(
    frames: tuple[StreamFrame, ...],
    full_probability: np.ndarray,
    full_latencies_ms: np.ndarray,
    refiner: RefinementPredictor,
    config: EchoStreamConfig,
) -> tuple[CachedThresholdFrame, ...]:
    """Compute registration and refiner candidates once for threshold replay.

    Each propagated/refined candidate is anchored to the previous always-full
    prediction. This makes all threshold settings comparable without rerunning
    either neural network for every setting.
    """
    if len(frames) != full_probability.shape[0] or len(frames) != len(full_latencies_ms):
        raise ValueError("frames, full probabilities, and latencies must align")
    assessor = ImageQualityAssessor(config.quality)
    propagator = PhaseCorrelationPropagator(
        upsample_factor=config.propagation.upsample_factor,
        max_translation_pixels=config.propagation.max_translation_pixels,
        max_registration_error=config.controller.max_registration_error,
        minimum_image_std=config.propagation.minimum_image_std,
    )
    cached: list[CachedThresholdFrame] = []
    previous_image: np.ndarray | None = None
    for position, frame in enumerate(frames):
        center = (
            frame.observed_center_slice if frame.observed_center_slice is not None else frame.image
        )
        quality_start = perf_counter_ns()
        quality = assessor.assess(center, previous_image)
        quality_ms = (perf_counter_ns() - quality_start) / 1_000_000.0
        propagated: np.ndarray | None = None
        refined: np.ndarray | None = None
        registration_valid = False
        registration_error = 0.0
        entropy = 0.0
        disagreement = 0.0
        reuse_latency = 0.0
        refine_latency = 0.0
        if position > 0 and previous_image is not None:
            propagation_start = perf_counter_ns()
            result = propagator.propagate(
                previous_image,
                center,
                full_probability[position - 1],
            )
            reuse_latency = (perf_counter_ns() - propagation_start) / 1_000_000.0
            registration_valid = result.valid
            registration_error = result.registration_error
            if result.valid:
                propagated = result.probability
                entropy = estimate_uncertainty(propagated, config.evaluation.threshold).mean_entropy
                disagreement = measure_temporal_consistency(
                    propagated,
                    full_probability[position - 1],
                    threshold=config.evaluation.threshold,
                ).aggregate_disagreement
                refinement = refiner.predict(center, propagated)
                refined_values = np.asarray(refinement.probabilities, dtype=np.float32)
                while refined_values.ndim > 2 and refined_values.shape[0] == 1:
                    refined_values = refined_values[0]
                refined = np.clip(refined_values, 0.0, 1.0)
                refine_latency = refinement.latency_ms
        cached.append(
            CachedThresholdFrame(
                frame=frame,
                quality=quality,
                full_probability=full_probability[position],
                propagated_probability=propagated,
                refined_probability=refined,
                change_score=quality.difference_from_previous,
                entropy_score=entropy,
                temporal_disagreement=disagreement,
                registration_valid=registration_valid,
                registration_error=registration_error,
                full_latency_ms=float(full_latencies_ms[position]),
                refine_latency_ms=refine_latency,
                reuse_latency_ms=reuse_latency,
                quality_latency_ms=quality_ms,
            )
        )
        previous_image = center
    return tuple(cached)


def replay_threshold_configuration(
    cached_cases: tuple[tuple[CachedThresholdFrame, ...], ...],
    setting: SweepConfiguration,
    *,
    threshold: float,
    peak_memory_mb: float,
) -> dict[str, float]:
    """Replay one policy over cached candidates and return accuracy/compute outcomes."""
    controller = AdaptiveController(setting.controller, setting.max_steps_since_full)
    case_dice: list[float] = []
    latencies: list[float] = []
    actions = {action.value: 0 for action in StreamAction}
    total_frames = 0
    for cached in cached_cases:
        if not cached:
            continue
        predicted: list[np.ndarray] = []
        targets: list[np.ndarray] = []
        has_previous = False
        steps_since_full = 0
        for item in cached:
            decision = controller.decide(
                item.quality,
                item.change_score,
                item.entropy_score,
                item.registration_error,
                steps_since_full,
                has_previous,
                registration_valid=item.registration_valid,
                temporal_disagreement=item.temporal_disagreement,
            )
            action = decision.action
            if action in {StreamAction.REUSE, StreamAction.REFINE} and not item.registration_valid:
                action = StreamAction.FULL
            if action is StreamAction.REFINE and item.refined_probability is None:
                action = StreamAction.FULL
            if action is StreamAction.FULL:
                current = item.full_probability
                latency = item.quality_latency_ms + item.reuse_latency_ms + item.full_latency_ms
                has_previous = True
                steps_since_full = 0
            elif action is StreamAction.REFINE:
                assert item.refined_probability is not None
                current = item.refined_probability
                latency = item.quality_latency_ms + item.reuse_latency_ms + item.refine_latency_ms
                has_previous = True
                steps_since_full += 1
            elif action is StreamAction.REUSE:
                assert item.propagated_probability is not None
                current = item.propagated_probability
                latency = item.quality_latency_ms + item.reuse_latency_ms
                has_previous = True
                steps_since_full += 1
            else:
                current = None
                latency = item.quality_latency_ms
                has_previous = False
                steps_since_full = 0
            actions[action.value] += 1
            total_frames += 1
            latencies.append(latency)
            if current is not None and item.frame.ground_truth is not None:
                predicted.append(current)
                targets.append(item.frame.ground_truth)
        case_dice.append(
            dice_score(np.stack(predicted), np.stack(targets), threshold=threshold)
            if predicted
            else 0.0
        )
    latency_array = np.asarray(latencies, dtype=np.float64)
    count = max(total_frames, 1)
    return {
        "mean_dice": float(np.mean(case_dice)) if case_dice else 0.0,
        "p95_latency_ms": float(np.percentile(latency_array, 95)) if latency_array.size else 0.0,
        "full_inference_rate": actions["full"] / count,
        "refinement_rate": actions["refine"] / count,
        "reuse_rate": actions["reuse"] / count,
        "abstention_rate": actions["abstain"] / count,
        "peak_memory_mb": peak_memory_mb,
    }
