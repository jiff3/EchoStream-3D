"""Propagation, temporal, uncertainty, quality, controller, and sweep tests."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy.ndimage import shift as ndi_shift

from echostream.config import AdaptiveControllerSettings, load_config
from echostream.quality import ImageQualityAssessor, estimate_uncertainty
from echostream.streaming import (
    AdaptiveController,
    ControllerObservation,
    PhaseCorrelationPropagator,
    measure_temporal_consistency,
    sweep_controller_thresholds,
)
from echostream.types import QualityMetrics, StreamAction


def _structured_image(size: int = 64) -> np.ndarray:
    y, x = np.mgrid[:size, :size]
    image = np.exp(-((y - 30) ** 2 + (x - 27) ** 2) / 80.0)
    image += 0.25 * np.exp(-((y - 16) ** 2 + (x - 46) ** 2) / 20.0)
    return image.astype(np.float32)


def _quality(score: float = 0.8) -> QualityMetrics:
    return QualityMetrics(score, 0.5, 0.05, 0.0, 0.0, 0.0)


def test_known_translation_and_probability_propagation() -> None:
    """Phase correlation recovers a known shift and applies it to probabilities."""
    previous = _structured_image()
    current = ndi_shift(
        previous,
        shift=(3, -4),
        order=1,
        mode="constant",
        cval=0.0,
        prefilter=False,
    )
    probability = (previous > 0.3).astype(np.float32)
    result = PhaseCorrelationPropagator(max_translation_pixels=8).propagate(
        previous,
        current,
        probability,
    )
    expected = ndi_shift(
        probability,
        shift=(3, -4),
        order=1,
        mode="constant",
        cval=0.0,
        prefilter=False,
    )
    assert result.valid
    assert result.shift_y == pytest.approx(3.0, abs=0.15)
    assert result.shift_x == pytest.approx(-4.0, abs=0.15)
    assert np.allclose(result.probability, expected, atol=0.05)
    assert 0.0 <= result.probability.min() <= result.probability.max() <= 1.0


def test_propagation_never_wraps_at_boundaries() -> None:
    """A prior translated beyond the right edge cannot reappear at the left edge."""
    previous = _structured_image()
    current = ndi_shift(previous, (0, 5), order=1, mode="constant", cval=0.0)
    probability = np.zeros_like(previous)
    probability[:, -3:] = 1.0
    result = PhaseCorrelationPropagator(max_translation_pixels=8).propagate(
        previous,
        current,
        probability,
    )
    assert result.valid
    assert np.count_nonzero(result.probability[:, :5]) == 0
    assert np.allclose(
        result.probability,
        ndi_shift(probability, (0, 5), order=1, mode="constant", cval=0.0),
    )


@pytest.mark.parametrize(
    ("previous", "current", "max_translation", "max_error"),
    [
        (np.zeros((32, 32), dtype=np.float32), np.zeros((32, 32), dtype=np.float32), 8.0, 0.35),
        (
            _structured_image(64),
            ndi_shift(_structured_image(64), (10, 0), mode="constant", cval=0.0),
            3.0,
            0.35,
        ),
        (
            np.random.default_rng(2).random((32, 32), dtype=np.float32),
            np.random.default_rng(3).random((32, 32), dtype=np.float32),
            8.0,
            0.01,
        ),
    ],
)
def test_invalid_registration_returns_safe_result(
    previous: np.ndarray,
    current: np.ndarray,
    max_translation: float,
    max_error: float,
) -> None:
    """Blank, excessive-motion, and unrelated slices return bounded invalid results."""
    probability = np.linspace(-0.2, 1.2, previous.size, dtype=np.float32).reshape(previous.shape)
    result = PhaseCorrelationPropagator(
        max_translation_pixels=max_translation,
        max_registration_error=max_error,
    ).propagate(previous, current, probability)
    assert not result.valid
    assert result.probability.shape == current.shape
    assert np.isfinite(result.probability).all()
    assert 0.0 <= result.probability.min() <= result.probability.max() <= 1.0


def test_temporal_consistency_detects_appearance_and_motion() -> None:
    """Temporal metrics expose area, centroid, boundary, and sudden-appearance changes."""
    empty = np.zeros((32, 32), dtype=np.float32)
    foreground = empty.copy()
    foreground[8:20, 10:22] = 0.9
    metrics = measure_temporal_consistency(foreground, empty, slices_since_full=3)
    assert metrics.probability_disagreement > 0
    assert metrics.binary_mask_disagreement > 0
    assert metrics.foreground_area_change > 0
    assert metrics.centroid_displacement == 1.0
    assert metrics.boundary_change > 0
    assert metrics.sudden_foreground_change
    assert metrics.slices_since_full == 3


def test_uncertainty_confident_uncertain_and_mc_measurements() -> None:
    """Entropy peaks at one-half while confidence and optional MC metrics remain bounded."""
    confident = estimate_uncertainty(np.full((16, 16), 0.01, dtype=np.float32))
    uncertain = estimate_uncertainty(np.full((16, 16), 0.5, dtype=np.float32))
    assert confident.mean_entropy < 0.1
    assert confident.confidence_margin > 0.9
    assert uncertain.mean_entropy == pytest.approx(1.0, abs=1e-5)
    assert uncertain.high_entropy_fraction == 1.0
    assert uncertain.confidence_margin == 0.0
    samples = np.stack([np.full((16, 16), value, dtype=np.float32) for value in (0.2, 0.5, 0.8)])
    mc = estimate_uncertainty(
        np.full((16, 16), 0.4, dtype=np.float32),
        mc_probabilities=samples,
    )
    assert mc.mc_variance is not None and mc.mc_variance > 0
    assert mc.deterministic_mc_disagreement == pytest.approx(0.1)
    assert mc.pixelwise_entropy is not None


def test_quality_behavior_for_clear_blank_noisy_dark_and_corrupted_images() -> None:
    """Individual diagnostics explain expected quality ordering across failure modes."""
    assessor = ImageQualityAssessor()
    y, x = np.mgrid[:64, :64]
    clear = np.clip(
        0.35 + 0.3 * np.sin(x / 6.0) + 0.2 * np.exp(-((y - 32) ** 2 + (x - 32) ** 2) / 150),
        0.0,
        1.0,
    ).astype(np.float32)
    blank = np.zeros_like(clear)
    dark = np.full_like(clear, 0.01)
    noisy = np.random.default_rng(5).random(clear.shape, dtype=np.float32)
    corrupted = clear.copy()
    corrupted[::4] = 0.0
    scores = {
        "clear": assessor.assess(clear),
        "blank": assessor.assess(blank),
        "dark": assessor.assess(dark),
        "noisy": assessor.assess(noisy),
        "corrupted": assessor.assess(corrupted),
    }
    assert scores["clear"].score > scores["noisy"].score
    assert scores["clear"].score > scores["corrupted"].score
    assert scores["blank"].score < 0.25
    assert scores["dark"].dark_pixel_fraction == 1.0
    assert scores["noisy"].speckle_estimate is not None
    assert scores["corrupted"].missing_row_fraction == pytest.approx(0.25)
    assert assessor.assess(clear, blank).difference_from_previous > 0


@pytest.mark.parametrize(
    ("expected", "kwargs"),
    [
        ("quality_below_threshold", {"quality": _quality(0.1)}),
        ("no_previous_prediction", {"has_previous": False}),
        ("invalid_registration", {"registration_valid": False}),
        ("full_refresh_interval", {"steps_since_full": 8}),
        ("large_input_change", {"change_score": 0.2}),
        ("high_predictive_entropy", {"entropy_score": 0.5}),
        ("high_temporal_disagreement", {"temporal_disagreement": 0.4}),
        ("moderate_input_change", {"change_score": 0.1}),
        ("moderate_predictive_entropy", {"entropy_score": 0.3}),
        ("stable_propagation", {}),
    ],
)
def test_every_controller_decision_branch(expected: str, kwargs: dict[str, object]) -> None:
    """Each ordered adaptive-controller rule emits its stable machine-readable reason."""
    values: dict[str, object] = {
        "quality": _quality(),
        "change_score": 0.01,
        "entropy_score": 0.01,
        "registration_error": 0.01,
        "steps_since_full": 1,
        "has_previous": True,
        "registration_valid": True,
        "temporal_disagreement": 0.01,
    }
    values.update(kwargs)
    controller = AdaptiveController(AdaptiveControllerSettings(), 8)
    decision = controller.decide(
        values["quality"],  # type: ignore[arg-type]
        float(values["change_score"]),
        float(values["entropy_score"]),
        float(values["registration_error"]),
        int(values["steps_since_full"]),
        bool(values["has_previous"]),
        registration_valid=bool(values["registration_valid"]),
        temporal_disagreement=float(values["temporal_disagreement"]),
    )
    assert decision.reason_code == expected
    assert decision.reason == decision.explanation
    assert len(decision.threshold_comparisons) == 8
    assert 0.0 <= decision.confidence <= 1.0


def test_controller_determinism_and_threshold_sweep() -> None:
    """Recorded signals replay identically and stricter settings alter action counts only."""
    observation = ControllerObservation(
        _quality(),
        change_score=0.1,
        entropy_score=0.1,
        registration_error=0.01,
        steps_since_full=1,
        has_previous=True,
        temporal_disagreement=0.01,
    )
    defaults = AdaptiveControllerSettings()
    permissive = replace(defaults, refine_change_threshold=0.15)
    first = sweep_controller_thresholds(
        [observation], [defaults, permissive], max_steps_since_full=8
    )
    second = sweep_controller_thresholds(
        [observation], [defaults, permissive], max_steps_since_full=8
    )
    assert first == second
    assert first[0].action_counts[StreamAction.REFINE.value] == 1
    assert first[1].action_counts[StreamAction.REUSE.value] == 1


def test_threshold_configuration_loading() -> None:
    """YAML profiles expose propagation, disagreement, quality, and perturbation thresholds."""
    config = load_config("configs/demo.yaml")
    assert config.controller.full_disagreement_threshold == pytest.approx(0.30)
    assert config.propagation.max_translation_pixels == pytest.approx(12.0)
    assert config.quality.edge_threshold == pytest.approx(0.08)
    assert config.refiner_training.boundary_flip_fraction == pytest.approx(0.12)
