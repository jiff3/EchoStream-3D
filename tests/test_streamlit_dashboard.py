"""Browser-independent Streamlit dashboard state, export, and validation tests."""

from __future__ import annotations

import gzip
import importlib
import io
import json
from dataclasses import replace
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from echostream.app.dashboard import (
    MOCK_MODE_LABEL,
    DashboardModels,
    DashboardSession,
    DashboardValidationError,
    DeterministicMockPredictor,
    build_dashboard_exports,
    discover_processed_cases,
    is_synthetic_demo_case,
    load_dashboard_models,
    prepare_mask_mesh,
    serialize_nifti_gz,
    validate_dashboard_paths,
)
from echostream.config import load_config
from echostream.models.inference import PredictionOutput
from echostream.types import CaseRecord, StreamFrame


class FixedPredictor:
    """Small deterministic predictor used to test dashboard state without a checkpoint."""

    def predict(
        self,
        values: np.ndarray,
        *,
        threshold: float | None = None,
        mc_samples: int = 1,
        seed: int | None = None,
    ) -> PredictionOutput:
        """Return the normalized center channel as a fixed probability output."""
        del seed
        assert mc_samples == 1
        selected_threshold = 0.5 if threshold is None else threshold
        array = np.asarray(values, dtype=np.float32)
        center = array[array.shape[0] // 2] if array.ndim == 3 else array
        probability = np.clip(center, 0.0, 1.0)[None, None]
        clipped = np.clip(probability, 1e-5, 1.0 - 1e-5)
        logits = np.log(clipped / (1.0 - clipped)).astype(np.float32)
        return PredictionOutput(
            logits=logits,
            probabilities=probability,
            masks=(probability >= selected_threshold).astype(np.uint8),
            latency_ms=0.1,
            device="cpu",
            model_type="fixed_test_predictor",
            mc_samples=1,
        )


def _frames() -> tuple[StreamFrame, ...]:
    frames: list[StreamFrame] = []
    shape = (3, 16, 16)
    for index in range(shape[0]):
        center = np.full(shape[1:], 0.25, dtype=np.float32)
        center[4:12, 5 + index : 11 + index] = 0.85
        window = np.repeat(center[None], 5, axis=0)
        target = center >= 0.5
        frames.append(
            StreamFrame(
                case_id="case_test",
                index=index,
                image=center,
                window=window,
                reference_mask=target,
                clean_window=window,
                observed_window=window,
                clean_center_slice=center,
                observed_center_slice=center,
                ground_truth=target,
                volume_shape=shape,
            )
        )
    return tuple(frames)


def _session(*, mock_mode: bool = False) -> DashboardSession:
    base = load_config("configs/smoke.yaml")
    config = replace(
        base,
        controller=replace(base.controller, abstain_quality_threshold=0.0),
    )
    models = DashboardModels(
        segmentation=DeterministicMockPredictor() if mock_mode else FixedPredictor(),
        refinement=None,
        device="cpu-mock" if mock_mode else "cpu",
        mock_mode=mock_mode,
        segmentation_checkpoint=None if mock_mode else "fixed-test-checkpoint.pt",
        refinement_checkpoint=None,
    )
    return DashboardSession(
        config,
        _frames(),
        models,
        stream_metadata={
            "direction": "forward",
            "corruption_profile": "none",
            "corruption_severity": 0.0,
            "random_seed": config.seed,
        },
    )


def test_model_loading_requires_checkpoint_or_explicit_mock() -> None:
    """Real inference rejects a missing checkpoint while mock mode remains explicit."""
    config = load_config("configs/smoke.yaml")
    with pytest.raises(DashboardValidationError, match="trained segmentation checkpoint"):
        load_dashboard_models(
            config,
            None,
            None,
            device_choice="cpu",
            threshold=0.5,
            mock_mode=False,
        )
    models = load_dashboard_models(
        config,
        None,
        None,
        device_choice="cpu",
        threshold=0.5,
        mock_mode=True,
    )
    assert models.mock_mode
    assert models.segmentation_checkpoint is None


def test_model_loading_reports_invalid_checkpoint(tmp_path: Path) -> None:
    """Malformed checkpoint content becomes a clear dashboard validation error."""
    checkpoint = tmp_path / "invalid.pt"
    checkpoint.write_bytes(b"not a torch checkpoint")
    config = load_config("configs/smoke.yaml")
    with pytest.raises(DashboardValidationError, match="Could not load segmentation checkpoint"):
        load_dashboard_models(
            config,
            checkpoint,
            None,
            device_choice="cpu",
            threshold=0.5,
            mock_mode=False,
        )


def test_mock_predictor_is_deterministic_and_labeled() -> None:
    """Interface-test predictions repeat exactly and carry no model provenance."""
    predictor = DeterministicMockPredictor()
    values = np.linspace(0.0, 1.0, 5 * 16 * 16, dtype=np.float32).reshape(5, 16, 16)
    first = predictor.predict(values)
    second = predictor.predict(values)
    assert np.array_equal(first.probabilities, second.probabilities)
    assert first.model_type == "mock_interface_only"
    assert "MOCK MODE" in MOCK_MODE_LABEL
    assert "NOT MODEL RESULTS" in MOCK_MODE_LABEL


def test_session_navigation_force_full_and_reset() -> None:
    """Playback processes finitely, supports forced inference, and resets all volumes."""
    session = _session()
    first = session.process_next()
    assert first is not None and first.frame.index == 0
    second = session.force_full_next()
    assert second is not None
    assert second.decision.reason_code == "manual_full_inference"
    assert session.processed_count == 2
    assert session.previous() is first
    assert session.jump_to_slice(2).frame.index == 2
    assert not session.has_remaining
    session.restart()
    probability, mask, validity = session.reconstructed_volumes()
    assert session.processed_count == 0
    assert session.current_result is None
    assert np.isnan(probability).all()
    assert not np.any(mask)
    assert not np.any(validity)


def test_export_generation_and_mock_labeling() -> None:
    """All in-memory downloads are nonempty and mock provenance is unmistakable."""
    session = _session(mock_mode=True)
    session.process_remaining()
    exports = build_dashboard_exports(session)
    table = pd.read_csv(io.BytesIO(exports.frame_csv))
    summary = json.loads(exports.summary_json)
    report = exports.report_markdown.decode("utf-8")
    assert len(table) == 3
    assert summary["processed_frames"] == 3
    assert summary["model"]["mock_mode"] is True
    assert summary["model"]["mock_label"] == MOCK_MODE_LABEL
    assert summary["stream_settings"]["direction"] == "forward"
    assert summary["stream_settings"]["corruption_profile"] == "none"
    assert MOCK_MODE_LABEL in report
    assert "research demonstration only" in report
    with np.load(io.BytesIO(exports.probability_npz)) as archive:
        assert archive["probability"].shape == (3, 16, 16)
        assert archive["validity"].shape == (3, 16, 16)


def test_nifti_serialization_is_compressed_and_loadable() -> None:
    """The exported gzip payload contains a valid shape-preserving NIfTI image."""
    values = np.zeros((3, 8, 9), dtype=np.uint8)
    values[1, 2:5, 3:7] = 1
    payload = serialize_nifti_gz(values)
    assert payload[:2] == b"\x1f\x8b"
    image = nib.Nifti1Image.from_bytes(gzip.decompress(payload))
    restored = np.asarray(image.dataobj)
    assert restored.shape == values.shape
    assert np.array_equal(restored, values)


def test_empty_and_bounded_mask_mesh_behavior() -> None:
    """Empty valid masks skip marching cubes and nonempty meshes obey face limits."""
    empty = np.zeros((8, 16, 16), dtype=bool)
    validity = np.ones_like(empty)
    assert prepare_mask_mesh(empty, validity) is None
    mask = empty.copy()
    mask[2:6, 4:12, 5:11] = True
    validity[:2] = False
    mesh = prepare_mask_mesh(mask, validity, max_voxels=512, max_faces=100)
    assert mesh is not None
    assert mesh.faces.shape[0] <= 100
    assert mesh.vertices_xyz.shape[1] == 3
    tiny = np.zeros((8, 16, 16), dtype=bool)
    tiny[7, 15, 15] = True
    assert prepare_mask_mesh(tiny, np.ones_like(tiny), max_voxels=8) is not None


def test_invalid_paths_return_actionable_messages(tmp_path: Path) -> None:
    """Configuration, processed-data, and checkpoint errors identify exact paths."""
    errors = validate_dashboard_paths(
        tmp_path / "missing.yaml",
        tmp_path / "missing-data",
        tmp_path / "missing.pt",
        tmp_path / "missing-refiner.pt",
        mock_mode=False,
    )
    combined = "\n".join(errors)
    assert "Configuration file does not exist" in combined
    assert "Processed-data directory does not exist" in combined
    assert "Segmentation checkpoint does not exist" in combined
    assert "Refinement checkpoint does not exist" in combined
    empty_directory = tmp_path / "processed"
    empty_directory.mkdir()
    with pytest.raises(DashboardValidationError, match=r"contains no case \.npz files"):
        discover_processed_cases(empty_directory)


def test_processed_case_discovery(tmp_path: Path) -> None:
    """Processed archives are discovered deterministically by case ID."""
    for case_id in ("case_b", "case_a"):
        np.savez_compressed(
            tmp_path / f"{case_id}.npz",
            image=np.zeros((2, 8, 8), dtype=np.float16),
            mask=np.zeros((2, 8, 8), dtype=np.uint8),
        )
    records = discover_processed_cases(tmp_path)
    assert [record.case_id for record in records] == ["case_a", "case_b"]
    assert all(isinstance(record, CaseRecord) for record in records)


def test_synthetic_demo_provenance_detection(tmp_path: Path) -> None:
    """Default generator provenance activates the visible synthetic-data label."""
    path = tmp_path / "case_0001.npz"
    metadata = {
        "case_id": "case_0001",
        "fingerprint": {"image_path": "C:/workspace/data/raw/case_0001/image.nii.gz"},
    }
    np.savez_compressed(
        path,
        image=np.zeros((2, 8, 8), dtype=np.float16),
        mask=np.zeros((2, 8, 8), dtype=np.uint8),
        metadata=np.asarray(json.dumps(metadata)),
    )
    assert is_synthetic_demo_case(path)


def test_app_module_import_smoke() -> None:
    """The executable Streamlit module imports without launching a browser."""
    module = importlib.import_module("app.streamlit_app")
    assert callable(module.run_application)
    assert module.configuration_path().suffix == ".yaml"
