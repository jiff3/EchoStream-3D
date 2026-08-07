"""Resource-audit reporting and threshold tests."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from echostream.config import EchoStreamConfig, load_config
from echostream.data.manifest import save_manifest
from echostream.resources import audit_project_resources, inspect_checkpoint
from echostream.types import CaseRecord


def _temporary_config(tmp_path: Path) -> EchoStreamConfig:
    config = load_config(Path("configs/smoke.yaml"))
    paths = replace(
        config.paths,
        root=str(tmp_path),
        raw_data="data/raw",
        processed_data="data/processed",
        manifests="data/manifests",
        artifacts="artifacts",
    )
    return replace(config, paths=paths)


def test_checkpoint_inspection_counts_model_state(tmp_path: Path) -> None:
    """Checkpoint inspection reports stored model tensors and architecture type."""
    checkpoint = tmp_path / "tiny.pt"
    torch.save(
        {
            "model_type": "unit_test_model",
            "model_state": {
                "weight": torch.zeros((3, 4)),
                "bias": torch.zeros(3),
            },
        },
        checkpoint,
    )
    record = inspect_checkpoint(checkpoint)
    assert record.model_type == "unit_test_model"
    assert record.parameter_count == 15
    assert record.size_bytes > 0
    assert record.inspection_error is None


def test_resource_audit_reports_sizes_counts_and_warnings(tmp_path: Path) -> None:
    """The project audit measures configured directories and flags low test limits."""
    config = _temporary_config(tmp_path)
    raw = tmp_path / "data" / "raw"
    processed = tmp_path / "data" / "processed"
    artifacts = tmp_path / "artifacts"
    raw.mkdir(parents=True)
    processed.mkdir(parents=True)
    artifacts.mkdir(parents=True)
    (raw / "raw.bin").write_bytes(b"r" * 31)
    (processed / "processed.bin").write_bytes(b"p" * 37)
    checkpoint = artifacts / "model.pt"
    torch.save(
        {"model_type": "unit_test_model", "model_state": {"weight": torch.ones(7)}},
        checkpoint,
    )

    report = audit_project_resources(
        config,
        storage_warning_bytes=1,
        checkpoint_warning_bytes=1,
        preprocessing_warning_bytes=1,
        memory_warning_bytes=1,
    )

    assert report.raw_data_bytes == 31
    assert report.processed_data_bytes == 37
    assert report.artifact_bytes == checkpoint.stat().st_size
    assert report.total_generated_bytes == 68 + checkpoint.stat().st_size
    assert report.estimated_preprocessing_bytes is None
    assert report.model_parameter_counts[str(checkpoint.resolve())] == 7
    assert report.current_process_memory_bytes > 0
    assert report.peak_process_memory_bytes >= report.current_process_memory_bytes
    assert any("storage" in warning.lower() for warning in report.warnings)
    assert any("checkpoint" in warning.lower() for warning in report.warnings)
    assert any("memory" in warning.lower() for warning in report.warnings)
    payload = report.to_dict()
    assert payload["total_generated_gib"] > 0
    assert payload["checkpoints"][0]["size_mib"] > 0


def test_invalid_checkpoint_is_reported_without_hiding_the_error(tmp_path: Path) -> None:
    """Unreadable checkpoint content becomes an explicit inspection warning."""
    checkpoint = tmp_path / "invalid.pt"
    checkpoint.write_text("not a torch checkpoint", encoding="utf-8")
    record = inspect_checkpoint(checkpoint)
    assert record.parameter_count is None
    assert record.inspection_error is not None


def test_resource_audit_warns_for_projected_preprocessing_size(tmp_path: Path) -> None:
    """A raw manifest activates the configured preprocessing-output warning."""
    config = _temporary_config(tmp_path)
    case_directory = tmp_path / "data" / "raw" / "case_0001"
    manifest_directory = tmp_path / "data" / "manifests"
    case_directory.mkdir(parents=True)
    image_path = case_directory / "image.npz"
    label_path = case_directory / "label.npz"
    np.savez_compressed(image_path, image=np.zeros((4, 8, 8), dtype=np.float32))
    np.savez_compressed(label_path, label=np.zeros((4, 8, 8), dtype=np.uint8))
    save_manifest(
        [
            CaseRecord(
                case_id="case_0001",
                patient_id="patient_0001",
                image_path=image_path,
                mask_path=label_path,
                split="train",
                slice_axis=0,
            )
        ],
        manifest_directory / config.data.manifest_name,
    )

    report = audit_project_resources(
        config,
        storage_warning_bytes=10**12,
        checkpoint_warning_bytes=10**12,
        preprocessing_warning_bytes=1,
        memory_warning_bytes=10**12,
    )

    assert report.estimated_preprocessing_bytes is not None
    assert report.estimated_preprocessing_bytes > 1
    assert any("preprocessing" in warning.lower() for warning in report.warnings)
