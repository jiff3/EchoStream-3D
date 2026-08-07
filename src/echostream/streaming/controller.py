"""Deterministic adaptive control and threshold sweeps for stream-compute allocation."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from echostream.config import AdaptiveControllerSettings
from echostream.types import (
    ControllerDecision,
    QualityMetrics,
    StreamAction,
    ThresholdComparison,
)


@dataclass(frozen=True)
class ControllerObservation:
    """Recorded controller inputs that can be replayed across threshold settings."""

    quality: QualityMetrics
    change_score: float
    entropy_score: float
    registration_error: float
    steps_since_full: int
    has_previous: bool
    registration_valid: bool = True
    temporal_disagreement: float = 0.0


@dataclass(frozen=True)
class ControllerSweepResult:
    """Action distribution and confidence produced by one controller setting."""

    settings: AdaptiveControllerSettings
    action_counts: dict[str, int]
    mean_confidence: float
    decisions: tuple[ControllerDecision, ...]


def _comparison(value: float, operator: str, threshold: float) -> ThresholdComparison:
    if operator == "<":
        triggered = value < threshold
    elif operator == ">":
        triggered = value > threshold
    elif operator == ">=":
        triggered = value >= threshold
    else:
        raise ValueError(f"Unsupported comparison operator: {operator}")
    return ThresholdComparison(value, operator, threshold, triggered)


def _threshold_confidence(value: float, threshold: float, *, below: bool) -> float:
    if below:
        distance = (threshold - value) / max(threshold, 1e-6)
    else:
        distance = (value - threshold) / max(1.0 - threshold, 1e-6)
    return float(np.clip(0.5 + 0.5 * distance, 0.0, 1.0))


class AdaptiveController:
    """Select full, refine, reuse, or abstain using ordered, auditable safety rules."""

    def __init__(self, settings: AdaptiveControllerSettings, max_steps_since_full: int) -> None:
        """Store decision thresholds and validate their ordering and periodic full limit."""
        if max_steps_since_full < 1:
            raise ValueError("max_steps_since_full must be positive")
        values = (
            settings.abstain_quality_threshold,
            settings.full_change_threshold,
            settings.refine_change_threshold,
            settings.full_entropy_threshold,
            settings.refine_entropy_threshold,
            settings.full_disagreement_threshold,
            settings.max_registration_error,
        )
        if any(not 0.0 <= value <= 1.0 for value in values):
            raise ValueError("Controller thresholds must be in [0, 1]")
        if settings.refine_change_threshold > settings.full_change_threshold:
            raise ValueError("refine_change_threshold cannot exceed full_change_threshold")
        if settings.refine_entropy_threshold > settings.full_entropy_threshold:
            raise ValueError("refine_entropy_threshold cannot exceed full_entropy_threshold")
        self.settings = settings
        self.max_steps_since_full = max_steps_since_full

    def decide(
        self,
        quality: QualityMetrics,
        change_score: float,
        entropy_score: float,
        registration_error: float,
        steps_since_full: int,
        has_previous: bool,
        *,
        registration_valid: bool = True,
        temporal_disagreement: float = 0.0,
    ) -> ControllerDecision:
        """Apply the documented rule order and return reasons, comparisons, and confidence."""
        if steps_since_full < 0:
            raise ValueError("steps_since_full must be non-negative")
        settings = self.settings
        comparisons = {
            "quality_below_abstain": _comparison(
                quality.score, "<", settings.abstain_quality_threshold
            ),
            "registration_error_above_max": _comparison(
                registration_error, ">", settings.max_registration_error
            ),
            "steps_since_full_at_limit": _comparison(
                float(steps_since_full), ">=", float(self.max_steps_since_full)
            ),
            "change_at_or_above_full": _comparison(
                change_score, ">=", settings.full_change_threshold
            ),
            "entropy_at_or_above_full": _comparison(
                entropy_score, ">=", settings.full_entropy_threshold
            ),
            "disagreement_at_or_above_full": _comparison(
                temporal_disagreement, ">=", settings.full_disagreement_threshold
            ),
            "change_at_or_above_refine": _comparison(
                change_score, ">=", settings.refine_change_threshold
            ),
            "entropy_at_or_above_refine": _comparison(
                entropy_score, ">=", settings.refine_entropy_threshold
            ),
        }
        invalid_registration = (
            not registration_valid
            or not np.isfinite(registration_error)
            or registration_error > settings.max_registration_error
        )
        if comparisons["quality_below_abstain"].triggered:
            action = StreamAction.ABSTAIN
            reason_code = "quality_below_threshold"
            explanation = "Input quality is below the configured reliability threshold."
            confidence = _threshold_confidence(
                quality.score, settings.abstain_quality_threshold, below=True
            )
        elif not has_previous:
            action = StreamAction.FULL
            reason_code = "no_previous_prediction"
            explanation = "No previous prediction is available for propagation."
            confidence = 1.0
        elif invalid_registration:
            action = StreamAction.FULL
            reason_code = "invalid_registration"
            explanation = "Adjacent-slice registration is invalid or exceeds its error limit."
            confidence = (
                1.0
                if not registration_valid
                else _threshold_confidence(
                    registration_error, settings.max_registration_error, below=False
                )
            )
        elif comparisons["steps_since_full_at_limit"].triggered:
            action = StreamAction.FULL
            reason_code = "full_refresh_interval"
            explanation = "The maximum number of slices since full inference was reached."
            confidence = float(
                np.clip(
                    0.5
                    + 0.5
                    * (steps_since_full - self.max_steps_since_full + 1)
                    / self.max_steps_since_full,
                    0.0,
                    1.0,
                )
            )
        elif comparisons["change_at_or_above_full"].triggered:
            action = StreamAction.FULL
            reason_code = "large_input_change"
            explanation = "The current slice differs substantially from the previous slice."
            confidence = _threshold_confidence(
                change_score, settings.full_change_threshold, below=False
            )
        elif comparisons["entropy_at_or_above_full"].triggered:
            action = StreamAction.FULL
            reason_code = "high_predictive_entropy"
            explanation = "Predictive entropy exceeds the full-inference threshold."
            confidence = _threshold_confidence(
                entropy_score, settings.full_entropy_threshold, below=False
            )
        elif comparisons["disagreement_at_or_above_full"].triggered:
            action = StreamAction.FULL
            reason_code = "high_temporal_disagreement"
            explanation = "Temporal prediction disagreement exceeds the safety threshold."
            confidence = _threshold_confidence(
                temporal_disagreement,
                settings.full_disagreement_threshold,
                below=False,
            )
        elif comparisons["change_at_or_above_refine"].triggered:
            action = StreamAction.REFINE
            reason_code = "moderate_input_change"
            explanation = "Moderate adjacent-slice change warrants lightweight refinement."
            confidence = _threshold_confidence(
                change_score, settings.refine_change_threshold, below=False
            )
        elif comparisons["entropy_at_or_above_refine"].triggered:
            action = StreamAction.REFINE
            reason_code = "moderate_predictive_entropy"
            explanation = "Moderate predictive entropy warrants lightweight refinement."
            confidence = _threshold_confidence(
                entropy_score, settings.refine_entropy_threshold, below=False
            )
        else:
            action = StreamAction.REUSE
            reason_code = "stable_propagation"
            explanation = "Quality, registration, change, entropy, and disagreement are stable."
            normalized_margins = [
                (quality.score - settings.abstain_quality_threshold)
                / max(1.0 - settings.abstain_quality_threshold, 1e-6),
                (settings.refine_change_threshold - change_score)
                / max(settings.refine_change_threshold, 1e-6),
                (settings.refine_entropy_threshold - entropy_score)
                / max(settings.refine_entropy_threshold, 1e-6),
                (settings.full_disagreement_threshold - temporal_disagreement)
                / max(settings.full_disagreement_threshold, 1e-6),
            ]
            confidence = float(np.clip(0.5 + 0.5 * min(normalized_margins), 0.0, 1.0))
        return ControllerDecision(
            action=action,
            reason=explanation,
            quality_score=quality.score,
            change_score=change_score,
            entropy_score=entropy_score,
            registration_error=registration_error,
            steps_since_full=steps_since_full,
            reason_code=reason_code,
            explanation=explanation,
            threshold_comparisons=comparisons,
            confidence=confidence,
            registration_valid=registration_valid,
            temporal_disagreement=temporal_disagreement,
        )


def sweep_controller_thresholds(
    observations: Sequence[ControllerObservation],
    settings_options: Sequence[AdaptiveControllerSettings],
    *,
    max_steps_since_full: int,
) -> tuple[ControllerSweepResult, ...]:
    """Replay recorded signals against multiple settings without rerunning a model."""
    results: list[ControllerSweepResult] = []
    for settings in settings_options:
        controller = AdaptiveController(settings, max_steps_since_full)
        decisions = tuple(
            controller.decide(
                observation.quality,
                observation.change_score,
                observation.entropy_score,
                observation.registration_error,
                observation.steps_since_full,
                observation.has_previous,
                registration_valid=observation.registration_valid,
                temporal_disagreement=observation.temporal_disagreement,
            )
            for observation in observations
        )
        counts = Counter(decision.action.value for decision in decisions)
        results.append(
            ControllerSweepResult(
                settings=settings,
                action_counts={
                    action.value: counts.get(action.value, 0) for action in StreamAction
                },
                mean_confidence=(
                    float(np.mean([decision.confidence for decision in decisions]))
                    if decisions
                    else 0.0
                ),
                decisions=decisions,
            )
        )
    return tuple(results)
