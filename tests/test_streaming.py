"""Quality, uncertainty, propagation, and controller tests."""

import numpy as np

from echostream.config import AdaptiveControllerSettings, QualityAssessmentSettings
from echostream.quality.assessment import assess_quality
from echostream.quality.uncertainty import estimate_uncertainty
from echostream.streaming.controller import AdaptiveController
from echostream.streaming.propagation import propagate_mask
from echostream.types import QualityMetrics, StreamAction


def _quality(score: float) -> QualityMetrics:
    return QualityMetrics(score, 0.5, 0.1, 0.0, 0.0, 0.0)


def test_controller_exposes_all_safety_actions() -> None:
    """Threshold combinations select each of the four public actions."""
    controller = AdaptiveController(AdaptiveControllerSettings(), max_steps_since_full=8)
    assert controller.decide(_quality(0.1), 0, 0, 0, 0, False).action is StreamAction.ABSTAIN
    assert controller.decide(_quality(0.8), 0, 0, 0, 0, False).action is StreamAction.FULL
    assert controller.decide(_quality(0.8), 0.1, 0, 0, 1, True).action is StreamAction.REFINE
    assert controller.decide(_quality(0.8), 0.01, 0.01, 0, 1, True).action is StreamAction.REUSE


def test_uncertainty_is_highest_at_half_probability() -> None:
    """Normalized binary entropy is one for an everywhere-ambiguous map."""
    metrics = estimate_uncertainty(np.full((8, 8), 0.5, dtype=np.float32))
    assert metrics.mean_entropy > 0.999
    assert metrics.confidence == 0.5


def test_quality_penalizes_blank_input() -> None:
    """A blank dropout slice scores lower than structured data."""
    settings = QualityAssessmentSettings()
    blank = assess_quality(np.zeros((32, 32), dtype=np.float32), settings)
    rng = np.random.default_rng(4)
    structured = assess_quality(rng.uniform(0.1, 0.9, (32, 32)).astype(np.float32), settings)
    assert blank.score < structured.score


def test_identity_propagation_preserves_mask() -> None:
    """Registration of identical slices leaves a mask nearly unchanged."""
    image = np.zeros((32, 32), dtype=np.float32)
    image[10:20, 12:22] = 1.0
    probability = image.copy()
    propagated, error = propagate_mask(probability, image, image)
    assert np.allclose(propagated, probability)
    assert 0.0 <= error <= 1.0
