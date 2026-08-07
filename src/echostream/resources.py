"""Local storage, checkpoint, model-size, and process-memory auditing."""

from __future__ import annotations

import pickle
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import psutil
import torch

from echostream.config import EchoStreamConfig
from echostream.data.manifest import load_manifest
from echostream.data.preprocessing import directory_size_bytes, projected_processed_size_bytes
from echostream.models.refinement import MaskRefiner
from echostream.models.segmentation import build_segmentation_model, count_trainable_parameters

GIB = 1024**3
MIB = 1024**2
DEFAULT_STORAGE_WARNING_BYTES = 35 * GIB
DEFAULT_CHECKPOINT_WARNING_BYTES = 500 * MIB
DEFAULT_PREPROCESSING_WARNING_BYTES = 20 * GIB


@dataclass(frozen=True)
class CheckpointResourceRecord:
    """Size and model-state information for one local checkpoint."""

    path: Path
    size_bytes: int
    model_type: str | None
    parameter_count: int | None
    inspection_error: str | None = None


@dataclass(frozen=True)
class ResourceAuditReport:
    """Resource measurements and threshold warnings for one project configuration."""

    raw_data_bytes: int
    processed_data_bytes: int
    artifact_bytes: int
    total_generated_bytes: int
    estimated_preprocessing_bytes: int | None
    current_process_memory_bytes: int
    peak_process_memory_bytes: int
    checkpoints: tuple[CheckpointResourceRecord, ...]
    model_parameter_counts: dict[str, int]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation with byte and MiB/GiB values."""
        payload = asdict(self)
        payload.update(
            {
                "raw_data_gib": self.raw_data_bytes / GIB,
                "processed_data_gib": self.processed_data_bytes / GIB,
                "artifact_gib": self.artifact_bytes / GIB,
                "total_generated_gib": self.total_generated_bytes / GIB,
                "estimated_preprocessing_gib": (
                    None
                    if self.estimated_preprocessing_bytes is None
                    else self.estimated_preprocessing_bytes / GIB
                ),
                "current_process_memory_mib": self.current_process_memory_bytes / MIB,
                "peak_process_memory_mib": self.peak_process_memory_bytes / MIB,
            }
        )
        payload["checkpoints"] = [
            {
                **asdict(record),
                "path": str(record.path),
                "size_mib": record.size_bytes / MIB,
            }
            for record in self.checkpoints
        ]
        return payload


def inspect_checkpoint(path: str | Path) -> CheckpointResourceRecord:
    """Inspect one checkpoint without reconstructing its model architecture."""
    selected = Path(path).resolve()
    size_bytes = selected.stat().st_size
    try:
        checkpoint = torch.load(selected, map_location="cpu", weights_only=False)
        if not isinstance(checkpoint, dict):
            raise ValueError("checkpoint root is not a mapping")
        state = checkpoint.get("model_state")
        if not isinstance(state, dict):
            raise KeyError("model_state")
        parameter_count = sum(
            int(value.numel()) for value in state.values() if isinstance(value, torch.Tensor)
        )
        model_type_value = checkpoint.get("model_type")
        model_type = None if model_type_value is None else str(model_type_value)
        return CheckpointResourceRecord(
            path=selected,
            size_bytes=size_bytes,
            model_type=model_type,
            parameter_count=parameter_count,
        )
    except (EOFError, KeyError, OSError, RuntimeError, TypeError, ValueError, pickle.UnpicklingError) as error:
        return CheckpointResourceRecord(
            path=selected,
            size_bytes=size_bytes,
            model_type=None,
            parameter_count=None,
            inspection_error=f"{type(error).__name__}: {error}",
        )


def estimate_configured_preprocessing_bytes(config: EchoStreamConfig) -> int | None:
    """Estimate preprocessing output from the configured raw manifest when present."""
    manifest = config.paths.resolve(config.paths.manifests) / config.data.manifest_name
    if not manifest.is_file():
        return None
    records = load_manifest(manifest, allow_empty_splits=True)
    return projected_processed_size_bytes(records, config)


def _configured_model_parameter_counts(config: EchoStreamConfig) -> dict[str, int]:
    with torch.random.fork_rng():
        torch.manual_seed(config.seed)
        baseline = build_segmentation_model(
            "unet2d",
            window_size=config.data.window_size,
            base_channels=config.model.base_channels,
            dropout=config.model.dropout,
            num_classes=config.model.num_classes,
            max_parameters=config.model.max_parameters,
        )
        segmentation = build_segmentation_model(
            "unet25d",
            window_size=config.data.window_size,
            base_channels=config.model.base_channels,
            dropout=config.model.dropout,
            num_classes=config.model.num_classes,
            max_parameters=config.model.max_parameters,
        )
        refiner = MaskRefiner(
            channels=config.refiner.channels,
            depth=config.refiner.depth,
            dropout=config.refiner.dropout,
            max_parameters=config.refiner.max_parameters,
        )
    return {
        "configured_unet2d": count_trainable_parameters(baseline),
        "configured_unet25d": count_trainable_parameters(segmentation),
        "configured_mask_refiner": count_trainable_parameters(refiner),
    }


def audit_project_resources(
    config: EchoStreamConfig,
    *,
    storage_warning_bytes: int = DEFAULT_STORAGE_WARNING_BYTES,
    checkpoint_warning_bytes: int = DEFAULT_CHECKPOINT_WARNING_BYTES,
    preprocessing_warning_bytes: int = DEFAULT_PREPROCESSING_WARNING_BYTES,
    memory_warning_bytes: int = 7 * GIB,
) -> ResourceAuditReport:
    """Measure configured project resources and produce actionable limit warnings."""
    thresholds = {
        "storage_warning_bytes": storage_warning_bytes,
        "checkpoint_warning_bytes": checkpoint_warning_bytes,
        "preprocessing_warning_bytes": preprocessing_warning_bytes,
        "memory_warning_bytes": memory_warning_bytes,
    }
    invalid = [name for name, value in thresholds.items() if value <= 0]
    if invalid:
        raise ValueError(f"Resource warning thresholds must be positive: {', '.join(invalid)}")

    raw_data = config.paths.resolve(config.paths.raw_data)
    processed_data = config.paths.resolve(config.paths.processed_data)
    artifact_directory = config.paths.resolve(config.paths.artifacts)
    raw_bytes = directory_size_bytes(raw_data)
    processed_bytes = directory_size_bytes(processed_data)
    artifact_bytes = directory_size_bytes(artifact_directory)
    total_bytes = raw_bytes + processed_bytes + artifact_bytes
    estimated_bytes = estimate_configured_preprocessing_bytes(config)

    checkpoint_paths = sorted(
        {
            path.resolve()
            for suffix in ("*.pt", "*.pth", "*.ckpt")
            for path in artifact_directory.rglob(suffix)
            if path.is_file()
        },
        key=str,
    ) if artifact_directory.is_dir() else []
    checkpoints = tuple(inspect_checkpoint(path) for path in checkpoint_paths)
    parameter_counts = _configured_model_parameter_counts(config)
    parameter_counts.update(
        {
            str(record.path): record.parameter_count
            for record in checkpoints
            if record.parameter_count is not None
        }
    )

    process_memory = psutil.Process().memory_info()
    current_memory = int(process_memory.rss)
    peak_memory = int(getattr(process_memory, "peak_wset", current_memory))
    warnings: list[str] = []
    if total_bytes > storage_warning_bytes:
        warnings.append(
            f"Generated project storage is {total_bytes / GIB:.2f} GiB, above the "
            f"{storage_warning_bytes / GIB:.2f} GiB safety limit."
        )
    if estimated_bytes is not None and estimated_bytes > preprocessing_warning_bytes:
        warnings.append(
            f"Estimated preprocessing output is {estimated_bytes / GIB:.2f} GiB, above the "
            f"{preprocessing_warning_bytes / GIB:.2f} GiB warning threshold."
        )
    for record in checkpoints:
        if record.size_bytes > checkpoint_warning_bytes:
            warnings.append(
                f"Checkpoint {record.path} is {record.size_bytes / MIB:.2f} MiB, above the "
                f"{checkpoint_warning_bytes / MIB:.2f} MiB warning threshold."
            )
        if record.inspection_error is not None:
            warnings.append(
                f"Checkpoint {record.path} could not be inspected: {record.inspection_error}"
            )
    if peak_memory > memory_warning_bytes:
        warnings.append(
            f"Peak process memory is {peak_memory / MIB:.2f} MiB, above the configured "
            f"{memory_warning_bytes / MIB:.2f} MiB threshold."
        )
    return ResourceAuditReport(
        raw_data_bytes=raw_bytes,
        processed_data_bytes=processed_bytes,
        artifact_bytes=artifact_bytes,
        total_generated_bytes=total_bytes,
        estimated_preprocessing_bytes=estimated_bytes,
        current_process_memory_bytes=current_memory,
        peak_process_memory_bytes=peak_memory,
        checkpoints=checkpoints,
        model_parameter_counts=parameter_counts,
        warnings=tuple(warnings),
    )
