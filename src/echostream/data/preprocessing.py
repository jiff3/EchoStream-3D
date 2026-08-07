"""One-case-at-a-time NIfTI/NPZ preprocessing into compressed archives."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from skimage.transform import resize

from echostream.config import EchoStreamConfig
from echostream.data.io import inspect_volume_shape, load_volume
from echostream.data.manifest import load_manifest, save_manifest
from echostream.types import CaseRecord, PreprocessedCaseMetadata


class ProcessedSizeWarning(UserWarning):
    """Warn that projected processed storage exceeds its configured safety level."""


def _finite_replacement(volume: np.ndarray) -> tuple[np.ndarray, int]:
    finite = np.isfinite(volume)
    nonfinite_count = int(volume.size - np.count_nonzero(finite))
    if not finite.any():
        return np.zeros(volume.shape, dtype=np.float32), nonfinite_count
    replacement = float(np.median(volume[finite]))
    clean = np.where(finite, volume, replacement)
    return np.asarray(clean, dtype=np.float32), nonfinite_count


def _normalize_with_parameters(
    volume: np.ndarray,
    lower_percentile: float,
    upper_percentile: float,
) -> tuple[np.ndarray, float, float, int]:
    clean, nonfinite_count = _finite_replacement(volume)
    percentiles = np.percentile(clean, [lower_percentile, upper_percentile])
    low, high = float(percentiles[0]), float(percentiles[1])
    if high <= low:
        return np.zeros_like(clean, dtype=np.float32), low, high, nonfinite_count
    clipped: np.ndarray = np.clip(clean, low, high)
    normalized: np.ndarray = ((clipped - low) / (high - low)).astype(np.float32)
    return normalized, low, high, nonfinite_count


def normalize_volume(
    volume: np.ndarray, lower_percentile: float, upper_percentile: float
) -> np.ndarray:
    """Replace nonfinite values, percentile-clip, and normalize into [0, 1]."""
    normalized, _, _, _ = _normalize_with_parameters(volume, lower_percentile, upper_percentile)
    return normalized


def resize_volume_slicewise(volume: np.ndarray, height: int, width: int, order: int) -> np.ndarray:
    """Resize in-plane dimensions while retaining the input slice count."""
    output = np.empty((volume.shape[0], height, width), dtype=np.float32)
    for index, image in enumerate(volume):
        output[index] = resize(
            image,
            (height, width),
            order=order,
            mode="edge",
            preserve_range=True,
            anti_aliasing=order > 0,
        ).astype(np.float32)
    return output


def _center_depth_crop(volume: np.ndarray, maximum_depth: int | None) -> np.ndarray:
    if maximum_depth is None or volume.shape[0] <= maximum_depth:
        return volume
    start = (volume.shape[0] - maximum_depth) // 2
    return volume[start : start + maximum_depth]


def _source_fingerprint(record: CaseRecord, config: EchoStreamConfig) -> dict[str, Any]:
    image_stat = record.image_path.stat()
    label_stat = None if record.label_path is None else record.label_path.stat()
    return {
        "image_path": str(record.image_path.resolve()),
        "image_size": image_stat.st_size,
        "image_mtime_ns": image_stat.st_mtime_ns,
        "label_path": None if record.label_path is None else str(record.label_path.resolve()),
        "label_size": None if label_stat is None else label_stat.st_size,
        "label_mtime_ns": None if label_stat is None else label_stat.st_mtime_ns,
        "slice_axis": record.slice_axis,
        "height": config.data.image_height,
        "width": config.data.image_width,
        "maximum_depth": config.preprocessing.maximum_depth,
        "lower_percentile": config.preprocessing.lower_percentile,
        "upper_percentile": config.preprocessing.upper_percentile,
        "store_float16": config.preprocessing.store_float16,
    }


def _read_archive_metadata(path: Path) -> dict[str, Any] | None:
    try:
        with np.load(path, allow_pickle=False) as archive:
            raw = archive["metadata"].item()
        parsed = json.loads(str(raw))
    except (KeyError, OSError, ValueError, json.JSONDecodeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _metadata_record(
    record: CaseRecord,
    output_path: Path,
    metadata: dict[str, Any],
) -> PreprocessedCaseMetadata:
    source_shape_values = metadata["original_shape"]
    output_shape_values = metadata["processed_shape"]
    spacing_values = metadata.get("spacing") or (1.0, 1.0, 1.0)
    affine_values = metadata.get("affine")
    affine = (
        np.eye(4, dtype=np.float32)
        if affine_values is None
        else np.asarray(affine_values, dtype=np.float32)
    )
    return PreprocessedCaseMetadata(
        case_id=record.case_id,
        patient_id=record.patient_id,
        source_shape=(
            int(source_shape_values[0]),
            int(source_shape_values[1]),
            int(source_shape_values[2]),
        ),
        output_shape=(
            int(output_shape_values[0]),
            int(output_shape_values[1]),
            int(output_shape_values[2]),
        ),
        source_spacing=(
            float(spacing_values[0]),
            float(spacing_values[1]),
            float(spacing_values[2]),
        ),
        affine=affine,
        split=record.split,
        output_path=output_path,
    )


def preprocess_case(record: CaseRecord, config: EchoStreamConfig) -> PreprocessedCaseMetadata:
    """Preprocess one case into its canonical compressed archive."""
    output_dir = config.paths.resolve(config.paths.processed_data)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = (output_dir / f"{record.case_id}.npz").resolve()
    fingerprint = _source_fingerprint(record, config)
    if output_path.is_file() and not config.preprocessing.overwrite:
        existing_metadata = _read_archive_metadata(output_path)
        if existing_metadata is not None and existing_metadata.get("fingerprint") == fingerprint:
            return _metadata_record(record, output_path, existing_metadata)

    image_volume = load_volume(record.image_path, "image", mmap=True)
    image_source = np.asarray(image_volume.array, dtype=np.float32)
    if image_source.ndim != 3:
        raise ValueError(f"Case {record.case_id}: image must be 3D; got shape {image_source.shape}")
    source_shape = (
        int(image_source.shape[0]),
        int(image_source.shape[1]),
        int(image_source.shape[2]),
    )
    image = np.moveaxis(image_source, record.slice_axis, 0)
    image = _center_depth_crop(image, config.preprocessing.maximum_depth)
    image, clip_low, clip_high, nonfinite_count = _normalize_with_parameters(
        image,
        config.preprocessing.lower_percentile,
        config.preprocessing.upper_percentile,
    )
    image = resize_volume_slicewise(
        image,
        config.data.image_height,
        config.data.image_width,
        order=1,
    )

    if record.label_path is None:
        mask = np.zeros_like(image, dtype=np.uint8)
        has_label = False
    else:
        label_source = np.asarray(
            load_volume(record.label_path, "label", mmap=True).array,
            dtype=np.float32,
        )
        if label_source.shape != image_source.shape:
            raise ValueError(
                f"Case {record.case_id}: label shape {label_source.shape} differs from image "
                f"shape {image_source.shape}"
            )
        label_source = np.nan_to_num(label_source, nan=0.0, posinf=0.0, neginf=0.0)
        if not np.allclose(label_source, np.rint(label_source), atol=1e-6):
            raise ValueError(f"Case {record.case_id}: label contains non-integer values")
        if label_source.size and (float(label_source.min()) < 0 or float(label_source.max()) > 255):
            raise ValueError(f"Case {record.case_id}: label classes must be in [0, 255]")
        oriented_label = np.moveaxis(label_source, record.slice_axis, 0)
        oriented_label = _center_depth_crop(oriented_label, config.preprocessing.maximum_depth)
        mask = resize_volume_slicewise(
            oriented_label,
            config.data.image_height,
            config.data.image_width,
            order=0,
        )
        mask = np.rint(mask).astype(np.uint8)
        has_label = True

    spacing = image_volume.spacing
    affine = image_volume.affine
    metadata: dict[str, Any] = {
        "case_id": record.case_id,
        "patient_id": record.patient_id,
        "split": record.split,
        "original_shape": source_shape,
        "processed_shape": tuple(int(value) for value in image.shape),
        "spacing": spacing,
        "affine": None if affine is None else affine.tolist(),
        "slice_axis": record.slice_axis,
        "has_label": has_label,
        "normalization": {
            "lower_percentile": config.preprocessing.lower_percentile,
            "upper_percentile": config.preprocessing.upper_percentile,
            "clip_low": clip_low,
            "clip_high": clip_high,
            "replacement_nonfinite_voxels": nonfinite_count,
            "output_range": [0.0, 1.0],
        },
        "image_dtype": "float16" if config.preprocessing.store_float16 else "float32",
        "mask_dtype": "uint8",
        "fingerprint": fingerprint,
    }
    image_to_store = (
        image.astype(np.float16) if config.preprocessing.store_float16 else image.astype(np.float32)
    )
    archive_values: dict[str, Any] = {
        "image": image_to_store,
        "mask": mask.astype(np.uint8),
        "metadata": np.asarray(json.dumps(metadata, sort_keys=True)),
    }
    if affine is not None:
        archive_values["affine"] = affine.astype(np.float32)
    np.savez_compressed(output_path, **archive_values)
    return _metadata_record(record, output_path, metadata)


def projected_processed_size_bytes(records: list[CaseRecord], config: EchoStreamConfig) -> int:
    """Estimate compressed-input-independent processed bytes before writing."""
    bytes_per_voxel = 3 if config.preprocessing.store_float16 else 5
    voxel_count = 0
    for record in records:
        shape = inspect_volume_shape(record.image_path, "image")
        if len(shape) != 3:
            raise ValueError(f"Case {record.case_id}: image must be 3D; got shape {shape}")
        depth = shape[record.slice_axis]
        if config.preprocessing.maximum_depth is not None:
            depth = min(depth, config.preprocessing.maximum_depth)
        voxel_count += depth * config.data.image_height * config.data.image_width
    return int(voxel_count * bytes_per_voxel * 1.05)


def directory_size_bytes(path: str | Path) -> int:
    """Return total regular-file bytes below a directory."""
    directory = Path(path)
    if not directory.exists():
        return 0
    return sum(item.stat().st_size for item in directory.rglob("*") if item.is_file())


def preprocess_dataset(config: EchoStreamConfig) -> Path:
    """Preprocess every manifest case sequentially and write the processed manifest."""
    source_manifest = config.paths.resolve(config.paths.manifests) / config.data.manifest_name
    records = load_manifest(source_manifest, allow_empty_splits=False)
    projected_bytes = projected_processed_size_bytes(records, config)
    warning_bytes = int(config.preprocessing.processed_size_warning_gb * 1024**3)
    if projected_bytes > warning_bytes:
        warnings.warn(
            f"Projected processed dataset size is {projected_bytes / 1024**3:.2f} GB, "
            f"exceeding the configured {config.preprocessing.processed_size_warning_gb:.2f} GB "
            "warning threshold.",
            ProcessedSizeWarning,
            stacklevel=2,
        )
    processed: list[CaseRecord] = []
    for record in records:
        metadata = preprocess_case(record, config)
        processed.append(
            CaseRecord(
                case_id=record.case_id,
                patient_id=record.patient_id,
                image_path=metadata.output_path,
                mask_path=None,
                split=record.split,
                slice_axis=0,
            )
        )
    path = config.paths.resolve(config.paths.manifests) / f"processed_{config.data.manifest_name}"
    return save_manifest(processed, path)
