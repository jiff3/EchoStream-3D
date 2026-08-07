"""Stateful quality-aware streaming inference with reconstructed volume state."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter_ns
from typing import Protocol

import numpy as np
import psutil

from echostream.config import EchoStreamConfig
from echostream.evaluation.metrics import dice_score
from echostream.models.inference import (
    PredictionOutput,
    RefinementPredictionOutput,
    RefinementPredictor,
    SegmentationPredictor,
)
from echostream.quality.assessment import ImageQualityAssessor
from echostream.quality.uncertainty import estimate_uncertainty
from echostream.streaming.controller import AdaptiveController
from echostream.streaming.propagation import PhaseCorrelationPropagator
from echostream.streaming.temporal import measure_temporal_consistency
from echostream.types import (
    ComponentLatencies,
    ControllerDecision,
    PropagatedPrediction,
    StreamAction,
    StreamFrame,
    StreamFrameResult,
    StreamSessionSummary,
    TemporalConsistencyMetrics,
    UncertaintyMetrics,
)


class SegmentationPredictorProtocol(Protocol):
    """Minimal segmentation predictor interface required by the streaming engine."""

    def predict(
        self,
        values: np.ndarray,
        *,
        threshold: float | None = None,
        mc_samples: int = 1,
        seed: int | None = None,
    ) -> PredictionOutput:
        """Return segmentation probabilities for one slice window."""
        ...


class RefinementPredictorProtocol(Protocol):
    """Minimal optional refiner predictor interface required by the streaming engine."""

    def predict(
        self,
        image: np.ndarray,
        propagated_probability: np.ndarray,
        *,
        threshold: float | None = None,
    ) -> RefinementPredictionOutput:
        """Return corrected probabilities for one image and propagated prior."""
        ...


UncertaintyCalculator = Callable[[np.ndarray, float], UncertaintyMetrics]


def _milliseconds(start_ns: int, end_ns: int) -> float:
    return (end_ns - start_ns) / 1_000_000.0


def _probability_map(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    while array.ndim > 2 and array.shape[0] == 1:
        array = array[0]
    if array.ndim != 2:
        raise ValueError(
            f"Binary streaming inference expected one probability map, got {array.shape}"
        )
    if not np.isfinite(array).all():
        raise ValueError("Predictor returned nonfinite probabilities")
    return np.clip(array, 0.0, 1.0).astype(np.float32)


class StreamingInferenceEngine:
    """Own models, adaptive state, reconstructed volumes, timings, and session statistics."""

    def __init__(
        self,
        segmentation_predictor: SegmentationPredictorProtocol,
        config: EchoStreamConfig,
        refinement_predictor: RefinementPredictorProtocol | None = None,
        *,
        propagator: PhaseCorrelationPropagator | None = None,
        quality_assessor: ImageQualityAssessor | None = None,
        uncertainty_calculator: UncertaintyCalculator = estimate_uncertainty,
        controller: AdaptiveController | None = None,
    ) -> None:
        """Configure all inference components and initialize empty case/session state."""
        self.segmentation_predictor = segmentation_predictor
        self.refinement_predictor = refinement_predictor
        self.config = config
        self.propagator = propagator or PhaseCorrelationPropagator(
            upsample_factor=config.propagation.upsample_factor,
            max_translation_pixels=config.propagation.max_translation_pixels,
            max_registration_error=config.controller.max_registration_error,
            minimum_image_std=config.propagation.minimum_image_std,
        )
        self.quality_assessor = quality_assessor or ImageQualityAssessor(config.quality)
        self.uncertainty_calculator = uncertainty_calculator
        self.controller = controller or AdaptiveController(
            config.controller,
            config.stream.max_steps_since_full,
        )
        self.current_case_id: str | None = None
        self.previous_observed_slice: np.ndarray | None = None
        self.previous_probability: np.ndarray | None = None
        self.steps_since_full = 0
        self.probability_volume: np.ndarray | None = None
        self.predicted_mask_volume: np.ndarray | None = None
        self.prediction_validity_volume: np.ndarray | None = None
        self.results: list[StreamFrameResult] = []
        self.peak_rss_mb = 0.0
        self._force_full = False

    @classmethod
    def from_checkpoints(
        cls,
        config: EchoStreamConfig,
        segmentation_checkpoint: str | Path,
        refiner_checkpoint: str | Path | None = None,
        *,
        device: str | None = None,
    ) -> StreamingInferenceEngine:
        """Construct predictors from checkpoints, disabling refinement when it is unavailable."""
        segmentation = SegmentationPredictor(
            segmentation_checkpoint,
            device=device,
            threshold=config.stream.threshold,
        )
        refinement: RefinementPredictor | None = None
        if refiner_checkpoint is not None:
            path = Path(refiner_checkpoint).expanduser().resolve()
            if path.is_file():
                refinement = RefinementPredictor(
                    path,
                    device=device,
                    threshold=config.stream.threshold,
                )
        return cls(segmentation, config, refinement)

    def reset(
        self,
        case_id: str | None = None,
        volume_shape: tuple[int, int, int] | None = None,
    ) -> None:
        """Clear temporal and reconstruction state, optionally preparing a new case volume."""
        self.current_case_id = case_id
        self.previous_observed_slice = None
        self.previous_probability = None
        self.steps_since_full = 0
        self.results = []
        self.peak_rss_mb = 0.0
        self._force_full = False
        if volume_shape is None:
            self.probability_volume = None
            self.predicted_mask_volume = None
            self.prediction_validity_volume = None
        else:
            if len(volume_shape) != 3 or any(value < 1 for value in volume_shape):
                raise ValueError("volume_shape must contain three positive dimensions")
            self.probability_volume = np.full(volume_shape, np.nan, dtype=np.float32)
            self.predicted_mask_volume = np.zeros(volume_shape, dtype=bool)
            self.prediction_validity_volume = np.zeros(volume_shape, dtype=bool)

    def force_full_inference(self) -> None:
        """Force the next processed frame to execute full segmentation inference."""
        self._force_full = True

    def clear_previous_prediction(self) -> None:
        """Discard the propagatable prior so the next reliable frame requires full inference."""
        self.previous_probability = None
        self.steps_since_full = 0

    def _ensure_case(self, frame: StreamFrame, image_shape: tuple[int, int]) -> None:
        requested_shape = frame.volume_shape or (frame.index + 1, *image_shape)
        if requested_shape[1:] != image_shape:
            raise ValueError("Frame volume_shape does not match its center-slice dimensions")
        if self.current_case_id != frame.case_id:
            self.reset(frame.case_id, requested_shape)
            return
        if self.probability_volume is None:
            self.reset(frame.case_id, requested_shape)
            return
        if frame.index >= self.probability_volume.shape[0]:
            expanded_depth = frame.index + 1
            old_probability = self.probability_volume
            old_mask = self.predicted_mask_volume
            old_validity = self.prediction_validity_volume
            self.probability_volume = np.full(
                (expanded_depth, *image_shape), np.nan, dtype=np.float32
            )
            self.predicted_mask_volume = np.zeros((expanded_depth, *image_shape), dtype=bool)
            self.prediction_validity_volume = np.zeros((expanded_depth, *image_shape), dtype=bool)
            self.probability_volume[: old_probability.shape[0]] = old_probability
            assert old_mask is not None and old_validity is not None
            self.predicted_mask_volume[: old_mask.shape[0]] = old_mask
            self.prediction_validity_volume[: old_validity.shape[0]] = old_validity

    @staticmethod
    def _override_decision(
        original: ControllerDecision,
        action: StreamAction,
        reason_code: str,
        explanation: str,
    ) -> ControllerDecision:
        return replace(
            original,
            action=action,
            reason=explanation,
            reason_code=reason_code,
            explanation=explanation,
            confidence=1.0,
        )

    def process_frame(self, frame: StreamFrame, *, force_full: bool = False) -> StreamFrameResult:
        """Process one frame, update safe state and reconstructed volumes, and record timings."""
        total_start = perf_counter_ns()
        observed_center = (
            frame.observed_center_slice if frame.observed_center_slice is not None else frame.image
        )
        observed_window = (
            frame.observed_window if frame.observed_window is not None else frame.window
        )
        if observed_center.ndim != 2 or observed_window.shape != (5, *observed_center.shape):
            raise ValueError("Streaming frames must contain an observed [5, H, W] window")
        self._ensure_case(frame, observed_center.shape)

        quality_start = perf_counter_ns()
        quality = self.quality_assessor.assess(observed_center, self.previous_observed_slice)
        quality_end = perf_counter_ns()

        propagation_start = perf_counter_ns()
        has_previous = (
            self.previous_observed_slice is not None and self.previous_probability is not None
        )
        propagation: PropagatedPrediction | None = None
        temporal: TemporalConsistencyMetrics | None = None
        if has_previous:
            assert (
                self.previous_observed_slice is not None and self.previous_probability is not None
            )
            propagation = self.propagator.propagate(
                self.previous_observed_slice,
                observed_center,
                self.previous_probability,
            )
            if propagation.valid:
                temporal = measure_temporal_consistency(
                    propagation.probability,
                    self.previous_probability,
                    threshold=self.config.stream.threshold,
                    slices_since_full=self.steps_since_full,
                )
        propagation_end = perf_counter_ns()

        uncertainty_ns = 0
        entropy_score = 0.0
        if propagation is not None and propagation.valid:
            uncertainty_start = perf_counter_ns()
            entropy_score = self.uncertainty_calculator(
                propagation.probability,
                self.config.stream.threshold,
            ).mean_entropy
            uncertainty_ns += perf_counter_ns() - uncertainty_start

        controller_start = perf_counter_ns()
        decision = self.controller.decide(
            quality,
            quality.difference_from_previous,
            entropy_score,
            0.0 if propagation is None else propagation.registration_error,
            self.steps_since_full,
            has_previous,
            registration_valid=propagation is not None and propagation.valid,
            temporal_disagreement=0.0 if temporal is None else temporal.aggregate_disagreement,
        )
        forced = force_full or self._force_full
        self._force_full = False
        if forced:
            decision = self._override_decision(
                decision,
                StreamAction.FULL,
                "manual_full_inference",
                "Full segmentation inference was manually requested for this frame.",
            )
        elif decision.action in {StreamAction.REUSE, StreamAction.REFINE} and (
            propagation is None or not propagation.valid
        ):
            decision = self._override_decision(
                decision,
                StreamAction.FULL,
                "invalid_registration_fallback",
                "Propagation was invalid, so full inference replaced unsafe reuse or refinement.",
            )
        elif decision.action is StreamAction.REFINE and self.refinement_predictor is None:
            decision = self._override_decision(
                decision,
                StreamAction.FULL,
                "refiner_unavailable_fallback",
                "The refinement model is unavailable, so full inference was used instead.",
            )
        controller_end = perf_counter_ns()

        segmentation_ms = 0.0
        refinement_ms = 0.0
        probability: np.ndarray | None
        if decision.action is StreamAction.ABSTAIN:
            probability = None
        elif decision.action is StreamAction.FULL:
            inference_start = perf_counter_ns()
            segmentation_output = self.segmentation_predictor.predict(
                observed_window,
                threshold=self.config.stream.threshold,
                mc_samples=1,
                seed=None,
            )
            probability = _probability_map(segmentation_output.probabilities)
            inference_end = perf_counter_ns()
            segmentation_ms = _milliseconds(inference_start, inference_end)
            self.steps_since_full = 0
        elif decision.action is StreamAction.REFINE:
            assert propagation is not None and propagation.valid
            assert self.refinement_predictor is not None
            inference_start = perf_counter_ns()
            refinement_output = self.refinement_predictor.predict(
                observed_center,
                propagation.probability,
                threshold=self.config.stream.threshold,
            )
            probability = _probability_map(refinement_output.probabilities)
            inference_end = perf_counter_ns()
            refinement_ms = _milliseconds(inference_start, inference_end)
            self.steps_since_full += 1
        else:
            assert propagation is not None and propagation.valid
            probability = propagation.probability
            self.steps_since_full += 1

        uncertainty: UncertaintyMetrics | None = None
        if probability is not None:
            uncertainty_start = perf_counter_ns()
            uncertainty = self.uncertainty_calculator(
                probability,
                self.config.stream.threshold,
            )
            uncertainty_ns += perf_counter_ns() - uncertainty_start
        mask = None if probability is None else probability >= self.config.stream.threshold
        valid = probability is not None
        ground_truth = (
            frame.ground_truth if frame.ground_truth is not None else frame.reference_mask
        )
        frame_dice = (
            None if mask is None or ground_truth is None else dice_score(mask, ground_truth)
        )

        assert self.probability_volume is not None
        assert self.predicted_mask_volume is not None
        assert self.prediction_validity_volume is not None
        if valid:
            assert probability is not None and mask is not None
            self.probability_volume[frame.index] = probability
            self.predicted_mask_volume[frame.index] = mask
            self.prediction_validity_volume[frame.index] = True
            self.previous_probability = probability
        else:
            self.probability_volume[frame.index] = np.nan
            self.predicted_mask_volume[frame.index] = False
            self.prediction_validity_volume[frame.index] = False
            self.previous_probability = None
        self.previous_observed_slice = observed_center.copy()
        total_end = perf_counter_ns()
        latencies = ComponentLatencies(
            quality_ms=_milliseconds(quality_start, quality_end),
            propagation_ms=_milliseconds(propagation_start, propagation_end),
            controller_ms=_milliseconds(controller_start, controller_end),
            segmentation_ms=segmentation_ms,
            refinement_ms=refinement_ms,
            uncertainty_ms=uncertainty_ns / 1_000_000.0,
            total_ms=_milliseconds(total_start, total_end),
        )
        result = StreamFrameResult(
            frame=frame,
            probability=probability,
            mask=mask,
            quality=quality,
            uncertainty=uncertainty,
            decision=decision,
            latency_ms=latencies.total_ms,
            propagation=propagation,
            temporal_consistency=temporal,
            component_latencies=latencies,
            prediction_valid=valid,
            dice=frame_dice,
        )
        self.results.append(result)
        self.peak_rss_mb = max(
            self.peak_rss_mb,
            psutil.Process().memory_info().rss / (1024 * 1024),
        )
        return result

    def _summary(
        self,
        session_id: str | None,
        output_directory: Path | None,
    ) -> StreamSessionSummary:
        if not self.results or self.current_case_id is None:
            raise ValueError("Cannot summarize an empty stream")
        counts = Counter(result.decision.action.value for result in self.results)
        count = len(self.results)
        latencies = np.asarray(
            [result.component_latencies.total_ms for result in self.results], dtype=np.float64
        )
        entropies = [
            result.uncertainty.mean_entropy
            for result in self.results
            if result.uncertainty is not None
        ]
        dice_values = [result.dice for result in self.results if result.dice is not None]
        valid_dice = float(np.mean(dice_values)) if dice_values else None
        return StreamSessionSummary(
            case_id=self.current_case_id,
            frame_count=count,
            action_counts={action.value: counts.get(action.value, 0) for action in StreamAction},
            abstention_rate=counts.get(StreamAction.ABSTAIN.value, 0) / count,
            mean_latency_ms=float(np.mean(latencies)),
            mean_quality=float(np.mean([result.quality.score for result in self.results])),
            mean_dice=valid_dice,
            peak_rss_mb=self.peak_rss_mb,
            results=tuple(self.results),
            full_inference_rate=counts.get(StreamAction.FULL.value, 0) / count,
            reuse_rate=counts.get(StreamAction.REUSE.value, 0) / count,
            refinement_rate=counts.get(StreamAction.REFINE.value, 0) / count,
            median_latency_ms=float(np.median(latencies)),
            p95_latency_ms=float(np.percentile(latencies, 95)),
            mean_entropy=float(np.mean(entropies)) if entropies else None,
            valid_frame_dice=valid_dice,
            session_id=session_id,
            output_directory=output_directory,
        )

    def run(
        self,
        frames: Iterable[StreamFrame],
        *,
        session_id: str | None = None,
        output_root: str | Path | None = None,
        save: bool = True,
    ) -> StreamSessionSummary:
        """Process a complete stream and optionally save all required session artifacts."""
        self.reset()
        for frame in frames:
            self.process_frame(frame)
        selected_session_id = session_id
        output_directory: Path | None = None
        if save:
            if self.current_case_id is None:
                raise ValueError("Cannot save an empty stream")
            selected_session_id = selected_session_id or (
                f"{self.current_case_id}_{datetime.now(UTC).strftime('%Y%m%dT%H%M%S%fZ')}"
            )
            root = (
                Path(output_root).expanduser().resolve()
                if output_root is not None
                else self.config.paths.resolve("artifacts") / "streams"
            )
            output_directory = root / selected_session_id
        summary = self._summary(selected_session_id, output_directory)
        if save:
            assert output_directory is not None
            assert self.probability_volume is not None
            assert self.predicted_mask_volume is not None
            assert self.prediction_validity_volume is not None
            from echostream.streaming.session import save_stream_session

            save_stream_session(
                summary,
                self.probability_volume,
                self.predicted_mask_volume,
                self.prediction_validity_volume,
                output_directory,
            )
        return summary
