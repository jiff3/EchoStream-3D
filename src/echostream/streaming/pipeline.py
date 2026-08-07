"""Stateful end-to-end incremental slice-stream processor."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from time import perf_counter

import numpy as np
import psutil
import torch

from echostream.config import EchoStreamConfig
from echostream.evaluation.metrics import dice_score
from echostream.models.refinement import MaskRefinementNet
from echostream.models.segmentation import CompactUNet
from echostream.quality.assessment import assess_quality
from echostream.quality.uncertainty import estimate_uncertainty
from echostream.streaming.controller import AdaptiveController
from echostream.streaming.propagation import PhaseCorrelationPropagator
from echostream.streaming.temporal import measure_temporal_consistency
from echostream.types import (
    PropagatedPrediction,
    StreamAction,
    StreamFrame,
    StreamFrameResult,
    StreamSessionSummary,
    TemporalConsistencyMetrics,
)


class StreamProcessor:
    """Execute quality-aware inference while retaining only adjacent-frame state."""

    def __init__(
        self,
        segmentation_model: CompactUNet,
        refinement_model: MaskRefinementNet,
        config: EchoStreamConfig,
        device: torch.device,
    ) -> None:
        """Prepare inference models, controller, and empty stream state."""
        self.segmentation_model = segmentation_model.to(device).eval()
        self.refinement_model = refinement_model.to(device).eval()
        self.config = config
        self.device = device
        self.controller = AdaptiveController(config.controller, config.stream.max_steps_since_full)
        self.propagator = PhaseCorrelationPropagator(
            upsample_factor=config.propagation.upsample_factor,
            max_translation_pixels=config.propagation.max_translation_pixels,
            max_registration_error=config.controller.max_registration_error,
            minimum_image_std=config.propagation.minimum_image_std,
        )
        self.previous_image: np.ndarray | None = None
        self.previous_probability: np.ndarray | None = None
        self.steps_since_full = 0

    def reset(self) -> None:
        """Discard state before starting a new independent case."""
        self.previous_image = None
        self.previous_probability = None
        self.steps_since_full = 0

    @torch.inference_mode()
    def process_frame(self, frame: StreamFrame) -> StreamFrameResult:
        """Process one ordered frame and update adjacent-frame state."""
        start = perf_counter()
        quality = assess_quality(frame.image, self.config.quality, self.previous_image)
        propagated: np.ndarray | None = None
        propagation_result: PropagatedPrediction | None = None
        temporal_consistency: TemporalConsistencyMetrics | None = None
        registration_error = 0.0
        registration_valid = False
        change = quality.temporal_change
        entropy = 0.0
        has_previous = self.previous_image is not None and self.previous_probability is not None
        if has_previous:
            assert self.previous_image is not None and self.previous_probability is not None
            propagation_result = self.propagator.propagate(
                self.previous_image,
                frame.image,
                self.previous_probability,
            )
            propagated = propagation_result.probability
            registration_error = propagation_result.registration_error
            registration_valid = propagation_result.valid
            entropy = estimate_uncertainty(propagated, self.config.stream.threshold).mean_entropy
            temporal_consistency = measure_temporal_consistency(
                propagated,
                self.previous_probability,
                threshold=self.config.stream.threshold,
                slices_since_full=self.steps_since_full,
            )
        decision = self.controller.decide(
            quality,
            change,
            entropy,
            registration_error,
            self.steps_since_full,
            has_previous,
            registration_valid=registration_valid,
            temporal_disagreement=(
                0.0 if temporal_consistency is None else temporal_consistency.aggregate_disagreement
            ),
        )
        probability: np.ndarray | None
        if decision.action is StreamAction.ABSTAIN:
            probability = None
        elif decision.action is StreamAction.FULL:
            inputs = torch.from_numpy(frame.window[None]).to(self.device)
            if self.segmentation_model.input_channels == 1:
                center = inputs.shape[1] // 2
                inputs = inputs[:, center : center + 1]
            probability = (
                torch.sigmoid(self.segmentation_model(inputs))[0, 0]
                .cpu()
                .numpy()
                .astype(np.float32)
            )
            self.steps_since_full = 0
        elif decision.action is StreamAction.REFINE:
            assert propagated is not None
            image_tensor = torch.from_numpy(frame.image[None, None]).to(self.device)
            propagated_tensor = torch.from_numpy(propagated[None, None]).to(self.device)
            probability = (
                torch.sigmoid(self.refinement_model(image_tensor, propagated_tensor))[0, 0]
                .cpu()
                .numpy()
                .astype(np.float32)
            )
            self.steps_since_full += 1
        else:
            assert propagated is not None
            probability = propagated
            self.steps_since_full += 1
        uncertainty = (
            None
            if probability is None
            else estimate_uncertainty(probability, self.config.stream.threshold)
        )
        mask = None if probability is None else probability >= self.config.stream.threshold
        self.previous_image = frame.image
        if probability is not None:
            self.previous_probability = probability
        else:
            self.previous_probability = None
        latency_ms = (perf_counter() - start) * 1000.0
        return StreamFrameResult(
            frame=frame,
            probability=probability,
            mask=mask,
            quality=quality,
            uncertainty=uncertainty,
            decision=decision,
            latency_ms=latency_ms,
            propagation=propagation_result,
            temporal_consistency=temporal_consistency,
        )

    def run(self, frames: Iterable[StreamFrame]) -> StreamSessionSummary:
        """Run a complete case stream and aggregate actions, timing, and Dice."""
        self.reset()
        results = tuple(self.process_frame(frame) for frame in frames)
        if not results:
            raise ValueError("Cannot run an empty stream")
        case_ids = {result.frame.case_id for result in results}
        if len(case_ids) != 1:
            raise ValueError("A stream session must contain exactly one case")
        counts = Counter(result.decision.action.value for result in results)
        dice_values = [
            dice_score(result.mask, result.frame.reference_mask)
            for result in results
            if result.mask is not None and result.frame.reference_mask is not None
        ]
        rss_mb = psutil.Process().memory_info().rss / (1024 * 1024)
        return StreamSessionSummary(
            case_id=results[0].frame.case_id,
            frame_count=len(results),
            action_counts={action.value: counts.get(action.value, 0) for action in StreamAction},
            abstention_rate=counts.get(StreamAction.ABSTAIN.value, 0) / len(results),
            mean_latency_ms=float(np.mean([result.latency_ms for result in results])),
            mean_quality=float(np.mean([result.quality.score for result in results])),
            mean_dice=float(np.mean(dice_values)) if dice_values else None,
            peak_rss_mb=float(rss_mb),
            results=results,
        )
