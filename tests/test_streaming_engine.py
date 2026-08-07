"""Volume simulator, corruption, stateful inference, and session integration tests."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from echostream.config import CorruptionScheduleEntry, EchoStreamConfig, load_config
from echostream.models.inference import PredictionOutput, RefinementPredictionOutput
from echostream.quality.corruptions import AVAILABLE_CORRUPTIONS, corrupt_image
from echostream.streaming.engine import StreamingInferenceEngine
from echostream.streaming.simulator import VolumeStreamSimulator
from echostream.types import StreamAction


class FakeSegmentationPredictor:
    """Deterministic segmentation predictor used to isolate stream control behavior."""

    def __init__(self) -> None:
        self.calls = 0

    def predict(
        self,
        values: np.ndarray,
        *,
        threshold: float | None = None,
        mc_samples: int = 1,
        seed: int | None = None,
    ) -> PredictionOutput:
        """Return a confident foreground probability from the center image."""
        del threshold, mc_samples, seed
        self.calls += 1
        center = values[values.shape[0] // 2]
        probability = np.where(center > 0.45, 0.95, 0.05).astype(np.float32)[None, None]
        logits = np.log(probability / (1.0 - probability))
        return PredictionOutput(
            logits=logits,
            probabilities=probability,
            masks=(probability >= 0.5).astype(np.uint8),
            latency_ms=0.0,
            device="cpu",
            model_type="unet25d",
            mc_samples=1,
        )


class FakeRefinementPredictor:
    """Deterministic refiner that makes the propagated probability more confident."""

    def __init__(self) -> None:
        self.calls = 0

    def predict(
        self,
        image: np.ndarray,
        propagated_probability: np.ndarray,
        *,
        threshold: float | None = None,
    ) -> RefinementPredictionOutput:
        """Return a bounded correction while recording invocation count."""
        del image, threshold
        self.calls += 1
        probability = np.where(
            propagated_probability >= 0.5,
            np.minimum(1.0, propagated_probability + 0.02),
            np.maximum(0.0, propagated_probability - 0.02),
        ).astype(np.float32)[None, None]
        clipped = np.clip(probability, 1e-5, 1.0 - 1e-5)
        return RefinementPredictionOutput(
            logits=np.log(clipped / (1.0 - clipped)).astype(np.float32),
            probabilities=probability,
            masks=(probability >= 0.5).astype(np.uint8),
            latency_ms=0.0,
            device="cpu",
        )


@pytest.fixture()
def processed_case(tmp_path: Path) -> Path:
    """Create a small normalized processed case with identical registerable slices."""
    y, x = np.mgrid[:32, :32]
    image = 0.2 + 0.65 * np.exp(-((y - 16) ** 2 + (x - 15) ** 2) / 55.0)
    image += 0.08 * np.sin(x / 3.0)
    image = np.clip(image, 0.0, 1.0).astype(np.float32)
    volume = np.stack([image for _ in range(6)])
    mask = (volume > 0.45).astype(np.uint8)
    path = tmp_path / "stream-case.npz"
    np.savez_compressed(path, image=volume.astype(np.float16), mask=mask)
    return path


def _config(*, action: str = "reuse", corrupt: bool = False) -> EchoStreamConfig:
    base = load_config("configs/demo.yaml")
    if action == "reuse":
        controller = replace(
            base.controller,
            abstain_quality_threshold=0.0,
            full_change_threshold=1.0,
            refine_change_threshold=1.0,
            full_entropy_threshold=1.0,
            refine_entropy_threshold=1.0,
            full_disagreement_threshold=1.0,
            max_registration_error=1.0,
        )
    elif action == "refine":
        controller = replace(
            base.controller,
            abstain_quality_threshold=0.0,
            full_change_threshold=1.0,
            refine_change_threshold=0.0,
            full_entropy_threshold=1.0,
            refine_entropy_threshold=1.0,
            full_disagreement_threshold=1.0,
            max_registration_error=1.0,
        )
    elif action == "abstain":
        controller = replace(base.controller, abstain_quality_threshold=1.0)
    else:
        raise ValueError(action)
    corruption = replace(
        base.corruption,
        enabled=corrupt,
        probability=1.0 if corrupt else 0.0,
        severity_min=0.3,
        severity_max=0.3,
        combined_min_corruptions=2,
        combined_max_corruptions=2,
    )
    return replace(base, controller=controller, corruption=corruption)


def test_clean_forward_and_reverse_stream_windows(processed_case: Path) -> None:
    """Simulator yields correct metadata, edge padding, bounds, and reverse ordering."""
    config = _config()
    forward = list(
        VolumeStreamSimulator(
            processed_case,
            config,
            case_id="case-a",
            corruption_profile="none",
            start_index=0,
            stop_index=4,
            frame_interval_ms=20.0,
        )
    )
    assert [frame.slice_index for frame in forward] == [0, 1, 2, 3]
    assert forward[0].timestamp == 0.0
    assert forward[1].timestamp == pytest.approx(0.02)
    assert forward[0].clean_window is not None
    assert forward[0].observed_window is not None
    assert forward[0].clean_window.shape == (5, 32, 32)
    assert np.array_equal(forward[0].clean_window[0], forward[0].clean_center_slice)
    assert np.array_equal(forward[0].clean_window[1], forward[0].clean_center_slice)
    assert np.array_equal(forward[0].clean_window, forward[0].observed_window)
    assert forward[0].ground_truth is not None
    assert forward[0].applied_corruptions == ()
    reverse = list(
        VolumeStreamSimulator(
            processed_case,
            config,
            case_id="case-a",
            direction="reverse",
            start_index=5,
            stop_index=2,
            corruption_profile="none",
        )
    )
    assert [frame.slice_index for frame in reverse] == [5, 4, 3]


def test_deterministic_combined_and_fixed_corruption(processed_case: Path) -> None:
    """Repeated iterations reproduce random profiles and fixed schedules exactly."""
    config = _config(corrupt=True)
    simulator = VolumeStreamSimulator(
        processed_case,
        config,
        corruption_profile="mixed",
        seed=19,
    )
    first = list(simulator)
    second = list(simulator)
    assert [frame.applied_corruptions for frame in first] == [
        frame.applied_corruptions for frame in second
    ]
    assert all(
        np.array_equal(left.observed_window, right.observed_window)
        for left, right in zip(first, second, strict=True)
    )
    assert any(not np.array_equal(frame.clean_window, frame.observed_window) for frame in first)
    scheduled_config = replace(
        config,
        corruption=replace(
            config.corruption,
            probability=0.0,
            fixed_schedule=(CorruptionScheduleEntry(2, "slice_dropout", 1.0),),
        ),
    )
    scheduled = list(
        VolumeStreamSimulator(
            processed_case,
            scheduled_config,
            corruption_profile="mixed",
        )
    )
    assert scheduled[1].applied_corruptions == ()
    assert scheduled[2].applied_corruptions[0].startswith("slice_dropout")
    assert np.count_nonzero(scheduled[2].observed_window) == 0


@pytest.mark.parametrize("mode", AVAILABLE_CORRUPTIONS)
def test_all_streaming_corruptions_preserve_range(mode: str) -> None:
    """Every supported corruption returns finite normalized data of the same shape."""
    image = np.linspace(0.0, 1.0, 32 * 32, dtype=np.float32).reshape(32, 32)
    output = corrupt_image(image, mode, 0.5, np.random.default_rng(7))
    assert output.shape == image.shape
    assert output.dtype == np.float32
    assert np.isfinite(output).all()
    assert 0.0 <= output.min() <= output.max() <= 1.0


def test_full_first_frame_then_reuse_and_manual_full(processed_case: Path) -> None:
    """A reliable stream starts full, reuses valid propagation, and honors manual full."""
    frames = list(VolumeStreamSimulator(processed_case, _config(), corruption_profile="none"))
    predictor = FakeSegmentationPredictor()
    engine = StreamingInferenceEngine(predictor, _config())
    first = engine.process_frame(frames[0])
    second = engine.process_frame(frames[1])
    engine.force_full_inference()
    third = engine.process_frame(frames[2])
    assert first.decision.action is StreamAction.FULL
    assert first.decision.reason_code == "no_previous_prediction"
    assert second.decision.action is StreamAction.REUSE
    assert third.decision.action is StreamAction.FULL
    assert third.decision.reason_code == "manual_full_inference"
    assert predictor.calls == 2


def test_invalid_registration_cannot_reuse(processed_case: Path) -> None:
    """A blank next observation invalidates registration and forces segmentation, never reuse."""
    config = _config()
    frames = list(VolumeStreamSimulator(processed_case, config, corruption_profile="none"))
    blank_window = np.zeros_like(frames[1].window)
    blank_frame = replace(
        frames[1],
        image=blank_window[2],
        window=blank_window,
        observed_center_slice=blank_window[2],
        observed_window=blank_window,
    )
    predictor = FakeSegmentationPredictor()
    engine = StreamingInferenceEngine(predictor, config)
    engine.process_frame(frames[0])
    result = engine.process_frame(blank_frame)
    assert result.decision.action is StreamAction.FULL
    assert result.decision.reason_code == "invalid_registration"
    assert predictor.calls == 2


def test_refinement_and_missing_refiner_fallback(processed_case: Path) -> None:
    """Moderate change invokes a refiner or safely falls back to an explained full pass."""
    config = _config(action="refine")
    frames = list(VolumeStreamSimulator(processed_case, config, corruption_profile="none"))
    refiner = FakeRefinementPredictor()
    engine = StreamingInferenceEngine(FakeSegmentationPredictor(), config, refiner)
    engine.process_frame(frames[0])
    refined = engine.process_frame(frames[1])
    assert refined.decision.action is StreamAction.REFINE
    assert refined.component_latencies.refinement_ms >= 0.0
    assert refiner.calls == 1
    fallback_predictor = FakeSegmentationPredictor()
    fallback_engine = StreamingInferenceEngine(fallback_predictor, config, None)
    fallback_engine.process_frame(frames[0])
    fallback = fallback_engine.process_frame(frames[1])
    assert fallback.decision.action is StreamAction.FULL
    assert fallback.decision.reason_code == "refiner_unavailable_fallback"
    assert fallback_predictor.calls == 2


def test_abstention_validity_and_clear_previous(processed_case: Path) -> None:
    """Abstention stores NaN plus invalidity, and clearing a prior forces a later full pass."""
    abstain_config = _config(action="abstain")
    frame = next(
        iter(VolumeStreamSimulator(processed_case, abstain_config, corruption_profile="none"))
    )
    abstain_engine = StreamingInferenceEngine(FakeSegmentationPredictor(), abstain_config)
    result = abstain_engine.process_frame(frame)
    assert result.decision.action is StreamAction.ABSTAIN
    assert result.probability is None and result.mask is None
    assert not result.prediction_valid
    assert abstain_engine.probability_volume is not None
    assert np.isnan(abstain_engine.probability_volume[frame.slice_index]).all()
    assert abstain_engine.prediction_validity_volume is not None
    assert not abstain_engine.prediction_validity_volume[frame.slice_index].any()
    reuse_config = _config()
    frames = list(VolumeStreamSimulator(processed_case, reuse_config, corruption_profile="none"))
    engine = StreamingInferenceEngine(FakeSegmentationPredictor(), reuse_config)
    engine.process_frame(frames[0])
    engine.clear_previous_prediction()
    after_clear = engine.process_frame(frames[1])
    assert after_clear.decision.action is StreamAction.FULL
    assert after_clear.decision.reason_code == "no_previous_prediction"


def test_case_change_resets_state_and_dimensions(processed_case: Path) -> None:
    """Changing case IDs clears prior results and allocates the new volume dimensions."""
    config = _config()
    first = next(
        iter(
            VolumeStreamSimulator(
                processed_case,
                config,
                case_id="case-a",
                corruption_profile="none",
            )
        )
    )
    second = next(
        iter(
            VolumeStreamSimulator(
                processed_case,
                config,
                case_id="case-b",
                corruption_profile="none",
            )
        )
    )
    engine = StreamingInferenceEngine(FakeSegmentationPredictor(), config)
    engine.process_frame(first)
    result = engine.process_frame(second)
    assert result.decision.reason_code == "no_previous_prediction"
    assert engine.current_case_id == "case-b"
    assert len(engine.results) == 1
    assert engine.probability_volume is not None
    assert engine.probability_volume.shape == (6, 32, 32)


def test_reverse_partial_stream_reconstructs_physical_indices(processed_case: Path) -> None:
    """Reverse acquisition writes predictions at original slice indices and leaves others invalid."""
    config = _config()
    simulator = VolumeStreamSimulator(
        processed_case,
        config,
        direction="reverse",
        start_index=5,
        stop_index=2,
        corruption_profile="none",
    )
    engine = StreamingInferenceEngine(FakeSegmentationPredictor(), config)
    summary = engine.run(simulator, save=False)
    assert summary.frame_count == 3
    assert engine.prediction_validity_volume is not None
    validity = engine.prediction_validity_volume
    assert not validity[:3].any()
    assert validity[3:].all()


def test_complete_session_files_latencies_and_volume_shapes(
    processed_case: Path,
    tmp_path: Path,
) -> None:
    """A complete clean stream writes every required artifact and complete latency columns."""
    config = _config()
    simulator = VolumeStreamSimulator(
        processed_case,
        config,
        case_id="case-session",
        corruption_profile="none",
    )
    engine = StreamingInferenceEngine(FakeSegmentationPredictor(), config)
    summary = engine.run(
        simulator,
        session_id="integration-session",
        output_root=tmp_path / "streams",
    )
    assert summary.frame_count == 6
    assert summary.output_directory is not None
    required = {
        "frame_results.csv",
        "session_summary.json",
        "probability_volume.npz",
        "predicted_mask.nii.gz",
        "validity_mask.nii.gz",
        "decision_timeline.png",
    }
    assert required == {path.name for path in summary.output_directory.iterdir()}
    frame_results = pd.read_csv(summary.output_directory / "frame_results.csv")
    required_columns = {
        "case_id",
        "slice_index",
        "action",
        "reason",
        "quality_score",
        "change_score",
        "entropy",
        "registration_error",
        "dice",
        "total_latency_ms",
        "quality_latency_ms",
        "propagation_latency_ms",
        "controller_latency_ms",
        "segmentation_latency_ms",
        "refinement_latency_ms",
        "uncertainty_latency_ms",
        "corruptions_applied",
    }
    assert required_columns <= set(frame_results.columns)
    assert (frame_results["total_latency_ms"] > 0).all()
    payload = json.loads(
        (summary.output_directory / "session_summary.json").read_text(encoding="utf-8")
    )
    assert payload["number_of_frames"] == 6
    with np.load(summary.output_directory / "probability_volume.npz") as archive:
        assert archive["probability"].shape == (6, 32, 32)
        assert archive["validity"].shape == (6, 32, 32)
    assert nib.load(summary.output_directory / "predicted_mask.nii.gz").shape == (6, 32, 32)
    assert nib.load(summary.output_directory / "validity_mask.nii.gz").shape == (6, 32, 32)
    assert summary.median_latency_ms > 0
    assert summary.p95_latency_ms >= summary.median_latency_ms
