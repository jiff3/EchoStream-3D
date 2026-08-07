"""Complete raw-ingestion, preprocessing, augmentation, and dataset tests."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from echostream.config import AugmentationSettings, EchoStreamConfig, load_config
from echostream.data.dataset import (
    SliceWindowDataset,
    augment_slice_window,
    make_slice_window,
)
from echostream.data.manifest import (
    ManifestValidationError,
    assign_patient_splits,
    load_manifest,
    save_manifest,
    scan_raw_directory,
    validate_case_record,
)
from echostream.data.preprocessing import preprocess_case
from echostream.data.synthetic import create_synthetic_case
from echostream.types import CaseRecord


def _temporary_config(tmp_path: Path, *, overwrite: bool = True) -> EchoStreamConfig:
    base = load_config("configs/smoke.yaml")
    return replace(
        base,
        paths=replace(base.paths, root=str(tmp_path)),
        preprocessing=replace(
            base.preprocessing,
            maximum_depth=None,
            overwrite=overwrite,
        ),
    )


def _write_npz_pair(
    case_dir: Path,
    image: np.ndarray,
    label: np.ndarray,
) -> tuple[Path, Path]:
    case_dir.mkdir(parents=True, exist_ok=True)
    image_path = case_dir / "image.npz"
    label_path = case_dir / "label.npz"
    np.savez_compressed(image_path, image=image)
    np.savez_compressed(label_path, label=label)
    return image_path, label_path


def _record(
    case_id: str,
    image_path: Path,
    label_path: Path | None,
    split: str = "train",
    patient_id: str | None = None,
) -> CaseRecord:
    return CaseRecord(
        case_id=case_id,
        patient_id=patient_id or case_id,
        image_path=image_path,
        mask_path=label_path,
        split=split,
        slice_axis=2,
    )


def test_synthetic_generation_is_deterministic() -> None:
    """Equal seeds produce exactly equal demonstration images and masks."""
    first = create_synthetic_case(32, 32, 8, np.random.default_rng(123))
    second = create_synthetic_case(32, 32, 8, np.random.default_rng(123))
    assert np.array_equal(first[0], second[0])
    assert np.array_equal(first[1], second[1])
    assert first[1].any()


def test_raw_scan_and_public_manifest_schema(tmp_path: Path) -> None:
    """Scanning validates a pair and manifests the required public columns."""
    image = np.linspace(0, 1, 12 * 10 * 5, dtype=np.float32).reshape(12, 10, 5)
    label = np.zeros_like(image, dtype=np.uint8)
    label[2:5, 3:7, 1:4] = 1
    _write_npz_pair(tmp_path / "raw" / "case_alpha", image, label)
    records = scan_raw_directory(tmp_path / "raw")
    manifest = save_manifest(records, tmp_path / "manifest.csv")
    columns = list(pd.read_csv(manifest).columns)
    assert columns[:4] == ["case_id", "image_path", "label_path", "split"]
    loaded = load_manifest(manifest)
    assert loaded[0].case_id == "case_alpha"


def test_manifest_validation_reports_affected_case(tmp_path: Path) -> None:
    """Shape and label failures identify the affected case in actionable errors."""
    image = np.ones((8, 8, 5), dtype=np.float32)
    label = np.ones((8, 8, 4), dtype=np.uint8)
    image_path, label_path = _write_npz_pair(tmp_path / "case_bad", image, label)
    with pytest.raises(ManifestValidationError, match=r"case_bad.*does not match"):
        validate_case_record(_record("case_bad", image_path, label_path))


def test_manifest_rejects_duplicate_ids_and_empty_foreground(tmp_path: Path) -> None:
    """Manifest identity and required-foreground constraints are enforced."""
    duplicate_manifest = tmp_path / "duplicates.csv"
    duplicate_manifest.write_text(
        "case_id,image_path,label_path,split\n"
        "same,image.npz,label.npz,train\n"
        "same,image2.npz,label2.npz,test\n",
        encoding="utf-8",
    )
    with pytest.raises(ManifestValidationError, match=r"duplicate.*same"):
        load_manifest(duplicate_manifest, require_files=False)

    image = np.ones((8, 8, 5), dtype=np.float32)
    label = np.zeros_like(image, dtype=np.uint8)
    image_path, label_path = _write_npz_pair(tmp_path / "empty_case", image, label)
    with pytest.raises(ManifestValidationError, match=r"empty_case.*no foreground"):
        validate_case_record(_record("empty_case", image_path, label_path))


def test_missing_and_corrupted_files_are_rejected(tmp_path: Path) -> None:
    """Raw discovery reports missing labels and unreadable images with case IDs."""
    missing_case = tmp_path / "missing" / "case_missing"
    missing_case.mkdir(parents=True)
    np.savez_compressed(missing_case / "image.npz", image=np.ones((5, 5, 5)))
    with pytest.raises(ManifestValidationError, match=r"case_missing.*label"):
        scan_raw_directory(tmp_path / "missing")

    corrupt_case = tmp_path / "corrupt" / "case_corrupt"
    corrupt_case.mkdir(parents=True)
    (corrupt_case / "image.npz").write_bytes(b"not a zip archive")
    np.savez_compressed(corrupt_case / "label.npz", label=np.ones((5, 5, 5)))
    with pytest.raises(ManifestValidationError, match=r"case_corrupt.*cannot load image"):
        scan_raw_directory(tmp_path / "corrupt")


def test_nonfinite_and_invalid_labels_are_rejected(tmp_path: Path) -> None:
    """Manifest validation rejects nonfinite images and non-integer labels."""
    image = np.ones((7, 7, 5), dtype=np.float32)
    image[0, 0, 0] = np.nan
    label = np.ones_like(image, dtype=np.float32)
    image_path, label_path = _write_npz_pair(tmp_path / "nan_case", image, label)
    with pytest.raises(ManifestValidationError, match=r"nan_case.*nonfinite"):
        validate_case_record(_record("nan_case", image_path, label_path))
    image[0, 0, 0] = 0.0
    label[0, 0, 0] = 0.5
    image_path, label_path = _write_npz_pair(tmp_path / "fraction_case", image, label)
    with pytest.raises(ManifestValidationError, match=r"fraction_case.*non-integer"):
        validate_case_record(_record("fraction_case", image_path, label_path))


def test_patient_level_splitting_is_isolated_and_preserves_explicit_split(
    tmp_path: Path,
) -> None:
    """Patients remain intact, all small-data splits are populated, and explicit splits persist."""
    placeholder = tmp_path / "unused.npz"
    records = [
        _record("a-1", placeholder, None, "train", "patient-a"),
        _record("a-2", placeholder, None, "", "patient-a"),
        _record("b", placeholder, None, "", "patient-b"),
        _record("c", placeholder, None, "", "patient-c"),
        _record("d", placeholder, None, "", "patient-d"),
    ]
    split = assign_patient_splits(records, seed=9)
    by_patient: dict[str, set[str]] = {}
    for item in split:
        by_patient.setdefault(item.patient_id, set()).add(item.split)
    assert all(len(values) == 1 for values in by_patient.values())
    assert next(item for item in split if item.case_id == "a-1").split == "train"
    assert {item.split for item in split} == {"train", "validation", "test"}


def test_preprocessing_shape_dtype_range_metadata_and_labels(tmp_path: Path) -> None:
    """Preprocessing preserves depth/classes and stores compact normalized arrays."""
    config = _temporary_config(tmp_path)
    image = np.linspace(-4, 8, 20 * 24 * 6, dtype=np.float32).reshape(20, 24, 6)
    image[0, 0, 0] = np.nan
    label = np.zeros_like(image, dtype=np.uint8)
    label[2:8, 3:10, 1:3] = 1
    label[10:15, 12:20, 3:6] = 2
    image_path, label_path = _write_npz_pair(tmp_path / "raw" / "case_multi", image, label)
    metadata = preprocess_case(_record("case_multi", image_path, label_path), config)
    with np.load(metadata.output_path, allow_pickle=False) as archive:
        processed_image = archive["image"]
        processed_mask = archive["mask"]
        stored_metadata = json.loads(str(archive["metadata"].item()))
    assert processed_image.shape == (6, 64, 64)
    assert processed_mask.shape == (6, 64, 64)
    assert processed_image.dtype == np.float16
    assert processed_mask.dtype == np.uint8
    assert np.isfinite(processed_image).all()
    assert 0.0 <= float(processed_image.min()) <= float(processed_image.max()) <= 1.0
    assert set(np.unique(processed_mask)) == {0, 1, 2}
    assert stored_metadata["original_shape"] == [20, 24, 6]
    assert stored_metadata["processed_shape"] == [6, 64, 64]
    assert stored_metadata["normalization"]["replacement_nonfinite_voxels"] == 1


def test_preprocessing_reuses_unchanged_canonical_archive(tmp_path: Path) -> None:
    """An unchanged case is not rewritten or duplicated on a second preprocessing pass."""
    config = _temporary_config(tmp_path, overwrite=False)
    image = np.ones((12, 12, 5), dtype=np.float32)
    label = np.zeros_like(image, dtype=np.uint8)
    label[3:8, 4:9, 1:4] = 1
    image_path, label_path = _write_npz_pair(tmp_path / "raw" / "stable", image, label)
    record = _record("stable", image_path, label_path)
    first = preprocess_case(record, config)
    first_mtime = first.output_path.stat().st_mtime_ns
    second = preprocess_case(record, config)
    assert second.output_path == first.output_path
    assert second.output_path.stat().st_mtime_ns == first_mtime
    assert list(second.output_path.parent.glob("stable*.npz")) == [second.output_path]


def test_window_extraction_at_first_and_last_slice() -> None:
    """Reflection padding returns the correct first and last context windows."""
    volume = np.arange(5, dtype=np.float32)[:, None, None]
    first = make_slice_window(volume, 0, 5, "reflect")[:, 0, 0]
    last = make_slice_window(volume, 4, 5, "reflect")[:, 0, 0]
    assert np.array_equal(first, np.array([2, 1, 0, 1, 2], dtype=np.float32))
    assert np.array_equal(last, np.array([2, 3, 4, 3, 2], dtype=np.float32))


def test_geometric_augmentation_is_consistent_across_channels() -> None:
    """All window channels and the target receive identical geometric transforms."""
    target = np.zeros((24, 24), dtype=np.uint8)
    target[6:15, 8:17] = 1
    window = np.repeat(target[None].astype(np.float32), 5, axis=0)
    settings = replace(
        AugmentationSettings(),
        horizontal_flip_probability=1.0,
        translation_probability=1.0,
        max_translation_pixels=3,
        rotation_probability=0.0,
        gain_probability=0.0,
        gaussian_noise_probability=0.0,
        blur_probability=0.0,
    )
    augmented, augmented_target = augment_slice_window(
        window, target, settings, np.random.default_rng(5)
    )
    assert all(np.array_equal(augmented[0], channel) for channel in augmented[1:])
    assert np.array_equal(augmented[0] >= 0.5, augmented_target.astype(bool))


def test_dataset_outputs_and_foreground_sampling(tmp_path: Path) -> None:
    """Dataset samples have the public schema and requested foreground weighting."""
    processed = tmp_path / "processed.npz"
    image = np.linspace(0, 1, 4 * 16 * 16, dtype=np.float32).reshape(4, 16, 16)
    mask = np.zeros_like(image, dtype=np.uint8)
    mask[1:3, 4:8, 5:9] = 1
    np.savez_compressed(processed, image=image.astype(np.float16), mask=mask)
    record = CaseRecord("case", "patient", processed, None, "train", 0)
    dataset = SliceWindowDataset(
        [record],
        3,
        case_cache_size=1,
        padding_mode="edge",
    )
    sample = dataset[0]
    assert set(sample) == {"image", "target", "case_id", "slice_index"}
    assert sample["image"].shape == (3, 16, 16)
    assert sample["target"].shape == (1, 16, 16)
    assert sample["image"].dtype == torch.float32
    assert sample["target"].dtype == torch.float32
    weights = dataset.sampling_weights(0.8)
    foreground_weight = sum(
        weight for weight, foreground in zip(weights, dataset.foreground, strict=True) if foreground
    )
    background_weight = sum(
        weight
        for weight, foreground in zip(weights, dataset.foreground, strict=True)
        if not foreground
    )
    assert foreground_weight == pytest.approx(0.8)
    assert background_weight == pytest.approx(0.2)
    multiclass = SliceWindowDataset([record], 3, binary=False)
    assert multiclass[1]["target"].dtype == torch.int64
