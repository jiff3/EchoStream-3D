"""Raw-data discovery, validation, manifests, and patient-level splitting."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from echostream.data.io import load_volume
from echostream.types import CaseRecord

_SPLITS = ("train", "validation", "test")
_REQUIRED_COLUMNS = ("case_id", "image_path", "label_path", "split")
_IMAGE_NAMES = ("image.nii.gz", "image.nii", "image.npz", "image.npy")
_LABEL_NAMES = ("label.nii.gz", "label.nii", "label.npz", "label.npy")


class ManifestValidationError(ValueError):
    """Raised when a manifest or one of its referenced cases is invalid."""


def save_manifest(records: list[CaseRecord], path: str | Path) -> Path:
    """Write records using the public CSV schema and return the resolved path."""
    output = Path(path).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "case_id": record.case_id,
            "image_path": str(record.image_path.resolve()),
            "label_path": "" if record.label_path is None else str(record.label_path.resolve()),
            "split": record.split,
            "patient_id": record.patient_id,
            "slice_axis": record.slice_axis,
        }
        for record in records
    ]
    pd.DataFrame(
        rows,
        columns=[*_REQUIRED_COLUMNS, "patient_id", "slice_axis"],
    ).to_csv(output, index=False)
    return output


def _manifest_volume_path(value: object, manifest_dir: Path) -> Path | None:
    text = str(value).strip()
    if not text:
        return None
    path = Path(text).expanduser()
    return (path if path.is_absolute() else manifest_dir / path).resolve()


def load_manifest(
    path: str | Path,
    require_files: bool = True,
    allow_empty_splits: bool = True,
) -> list[CaseRecord]:
    """Load a CSV manifest, accepting `label_path` and legacy `mask_path` columns."""
    manifest_path = Path(path).resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest does not exist: {manifest_path}")
    frame = pd.read_csv(manifest_path, keep_default_na=False)
    if "label_path" not in frame.columns and "mask_path" in frame.columns:
        frame = frame.rename(columns={"mask_path": "label_path"})
    missing = sorted(set(_REQUIRED_COLUMNS) - set(frame.columns))
    if missing:
        raise ManifestValidationError(f"Manifest is missing column(s): {', '.join(missing)}")
    if frame.empty:
        raise ManifestValidationError("Manifest contains no cases")
    duplicate_ids = sorted(
        frame.loc[frame["case_id"].duplicated(False), "case_id"].astype(str).unique()
    )
    if duplicate_ids:
        raise ManifestValidationError(
            f"Manifest case IDs must be unique; duplicate(s): {', '.join(duplicate_ids)}"
        )
    records: list[CaseRecord] = []
    for row in frame.itertuples(index=False):
        case_id = str(row.case_id).strip()
        if not case_id:
            raise ManifestValidationError("Manifest contains an empty case_id")
        image_path = _manifest_volume_path(row.image_path, manifest_path.parent)
        label_path = _manifest_volume_path(row.label_path, manifest_path.parent)
        assert image_path is not None
        if require_files and not image_path.is_file():
            raise FileNotFoundError(f"Case {case_id}: image does not exist: {image_path}")
        if require_files and label_path is not None and not label_path.is_file():
            raise FileNotFoundError(f"Case {case_id}: label does not exist: {label_path}")
        split = str(row.split).strip()
        if split and split not in _SPLITS:
            raise ManifestValidationError(
                f"Case {case_id}: split must be train, validation, test, or empty; got {split!r}"
            )
        if not split and not allow_empty_splits:
            raise ManifestValidationError(f"Case {case_id}: split is empty")
        patient_value = getattr(row, "patient_id", case_id)
        patient_id = str(patient_value).strip() or case_id
        slice_axis_value = getattr(row, "slice_axis", 2)
        records.append(
            CaseRecord(
                case_id=case_id,
                patient_id=patient_id,
                image_path=image_path,
                mask_path=label_path,
                split=split,
                slice_axis=int(str(slice_axis_value)),
            )
        )
    _validate_split_isolation(records)
    return records


def validate_case_record(record: CaseRecord, labels_required: bool = True) -> None:
    """Validate dimensionality, finiteness, alignment, labels, and foreground."""
    try:
        image = load_volume(record.image_path, "image", mmap=True).array
    except (FileNotFoundError, OSError, ValueError) as error:
        raise ManifestValidationError(
            f"Case {record.case_id}: cannot load image: {error}"
        ) from error
    if image.ndim != 3:
        raise ManifestValidationError(
            f"Case {record.case_id}: image must be three-dimensional; got shape {image.shape}"
        )
    if not np.isfinite(image).all():
        raise ManifestValidationError(f"Case {record.case_id}: image contains nonfinite values")
    if record.label_path is None:
        if labels_required:
            raise ManifestValidationError(f"Case {record.case_id}: label is required but missing")
        return
    try:
        label = load_volume(record.label_path, "label", mmap=True).array
    except (FileNotFoundError, OSError, ValueError) as error:
        raise ManifestValidationError(
            f"Case {record.case_id}: cannot load label: {error}"
        ) from error
    if label.ndim != 3:
        raise ManifestValidationError(
            f"Case {record.case_id}: label must be three-dimensional; got shape {label.shape}"
        )
    if image.shape != label.shape:
        raise ManifestValidationError(
            f"Case {record.case_id}: image shape {image.shape} does not match label shape {label.shape}"
        )
    if not np.isfinite(label).all():
        raise ManifestValidationError(f"Case {record.case_id}: label contains nonfinite values")
    if not np.allclose(label, np.rint(label), atol=1e-6):
        raise ManifestValidationError(f"Case {record.case_id}: label contains non-integer values")
    if label.size and (float(np.min(label)) < 0 or float(np.max(label)) > 255):
        raise ManifestValidationError(
            f"Case {record.case_id}: label values must be integer classes in [0, 255]"
        )
    if labels_required and not np.any(label > 0):
        raise ManifestValidationError(f"Case {record.case_id}: label has no foreground voxels")


def validate_manifest_records(records: list[CaseRecord], labels_required: bool = True) -> None:
    """Validate uniqueness, split isolation, and every referenced case volume."""
    if not records:
        raise ManifestValidationError("No cases were provided")
    case_counts = Counter(record.case_id for record in records)
    duplicate_ids = sorted(case_id for case_id, count in case_counts.items() if count > 1)
    if duplicate_ids:
        raise ManifestValidationError(
            f"Case IDs must be unique; duplicate(s): {', '.join(duplicate_ids)}"
        )
    _validate_split_isolation(records)
    for record in records:
        validate_case_record(record, labels_required)


def _find_case_file(case_dir: Path, names: tuple[str, ...]) -> Path | None:
    for name in names:
        candidate = case_dir / name
        if candidate.is_file():
            return candidate.resolve()
    return None


def scan_raw_directory(
    raw_directory: str | Path,
    *,
    labels_required: bool = True,
) -> list[CaseRecord]:
    """Discover case directories, validate pairs, and return unsplit records."""
    raw_dir = Path(raw_directory).expanduser().resolve()
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw-data directory does not exist: {raw_dir}")
    case_directories = sorted(path for path in raw_dir.iterdir() if path.is_dir())
    if not case_directories:
        raise ManifestValidationError(f"No case directories found beneath {raw_dir}")
    records: list[CaseRecord] = []
    for case_dir in case_directories:
        case_id = case_dir.name
        image_path = _find_case_file(case_dir, _IMAGE_NAMES)
        label_path = _find_case_file(case_dir, _LABEL_NAMES)
        if image_path is None:
            raise ManifestValidationError(
                f"Case {case_id}: expected one of {', '.join(_IMAGE_NAMES)}"
            )
        if labels_required and label_path is None:
            raise ManifestValidationError(
                f"Case {case_id}: expected one of {', '.join(_LABEL_NAMES)}"
            )
        record = CaseRecord(case_id, case_id, image_path, label_path, "", 2)
        validate_case_record(record, labels_required)
        records.append(record)
    _validate_split_isolation(records)
    return records


def _validate_split_isolation(records: list[CaseRecord]) -> None:
    patient_splits: dict[str, set[str]] = defaultdict(set)
    case_splits: dict[str, set[str]] = defaultdict(set)
    for record in records:
        if record.split:
            patient_splits[record.patient_id].add(record.split)
            case_splits[record.case_id].add(record.split)
    conflicting_cases = sorted(
        case_id for case_id, splits in case_splits.items() if len(splits) > 1
    )
    if conflicting_cases:
        raise ManifestValidationError(
            f"Cases appear in multiple partitions: {', '.join(conflicting_cases)}"
        )
    conflicting_patients = sorted(
        patient_id for patient_id, splits in patient_splits.items() if len(splits) > 1
    )
    if conflicting_patients:
        raise ManifestValidationError(
            f"Patient-level leakage across splits: {', '.join(conflicting_patients)}"
        )


def _target_split_counts(
    patient_count: int,
    train_fraction: float,
    validation_fraction: float,
    test_fraction: float,
) -> dict[str, int]:
    fractions = dict(
        zip(_SPLITS, (train_fraction, validation_fraction, test_fraction), strict=True)
    )
    raw = {split: patient_count * fraction for split, fraction in fractions.items()}
    counts = {split: int(np.floor(value)) for split, value in raw.items()}
    remaining = patient_count - sum(counts.values())
    order = sorted(
        _SPLITS, key=lambda split: (raw[split] - counts[split], fractions[split]), reverse=True
    )
    for split in order[:remaining]:
        counts[split] += 1
    positive_splits = [split for split, fraction in fractions.items() if fraction > 0]
    if patient_count >= len(positive_splits):
        for split in positive_splits:
            if counts[split] == 0:
                donor = max(positive_splits, key=lambda item: counts[item])
                if counts[donor] > 1:
                    counts[donor] -= 1
                    counts[split] += 1
    return counts


def assign_patient_splits(
    records: list[CaseRecord],
    *,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 42,
) -> list[CaseRecord]:
    """Assign unsplit patients deterministically while preserving explicit splits."""
    if not records:
        raise ManifestValidationError("Cannot split an empty manifest")
    if abs(train_fraction + validation_fraction + test_fraction - 1.0) > 1e-6:
        raise ValueError("Split fractions must sum to 1.0")
    _validate_split_isolation(records)
    grouped: dict[str, list[CaseRecord]] = defaultdict(list)
    for record in records:
        grouped[record.patient_id].append(record)
    targets = _target_split_counts(len(grouped), train_fraction, validation_fraction, test_fraction)
    assignments: dict[str, str] = {}
    counts = Counter[str]()
    for patient_id, patient_records in grouped.items():
        explicit = {record.split for record in patient_records if record.split}
        if len(explicit) > 1:
            raise ManifestValidationError(
                f"Patient {patient_id}: explicit records span multiple splits"
            )
        if explicit:
            split = explicit.pop()
            assignments[patient_id] = split
            counts[split] += 1
    unassigned = sorted(set(grouped) - set(assignments))
    rng = np.random.default_rng(seed)
    rng.shuffle(unassigned)
    fractions = {
        "train": train_fraction,
        "validation": validation_fraction,
        "test": test_fraction,
    }
    for patient_id in unassigned:
        deficits = {split: targets[split] - counts[split] for split in _SPLITS}
        if max(deficits.values()) > 0:
            split = max(_SPLITS, key=lambda item: (deficits[item], fractions[item]))
        else:
            split = min(
                (item for item in _SPLITS if fractions[item] > 0),
                key=lambda item: counts[item] / fractions[item],
            )
        assignments[patient_id] = split
        counts[split] += 1
    finalized = [replace(record, split=assignments[record.patient_id]) for record in records]
    _validate_split_isolation(finalized)
    return finalized


def save_split_metadata(
    manifest_path: str | Path,
    records: list[CaseRecord],
    *,
    seed: int,
    fractions: dict[str, float],
) -> Path:
    """Write a JSON sidecar recording deterministic split provenance and counts."""
    path = Path(manifest_path).resolve()
    metadata_path = path.with_suffix(path.suffix + ".metadata.json")
    counts = Counter(record.split for record in records)
    payload = {
        "seed": seed,
        "fractions": fractions,
        "case_counts": {split: counts.get(split, 0) for split in _SPLITS},
        "patient_counts": {
            split: len({record.patient_id for record in records if record.split == split})
            for split in _SPLITS
        },
    }
    metadata_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return metadata_path


def finalize_manifest(
    records: list[CaseRecord],
    output_path: str | Path,
    *,
    train_fraction: float,
    validation_fraction: float,
    test_fraction: float,
    seed: int,
) -> Path:
    """Split unsplit patients, save the CSV, and record split provenance."""
    finalized = assign_patient_splits(
        records,
        train_fraction=train_fraction,
        validation_fraction=validation_fraction,
        test_fraction=test_fraction,
        seed=seed,
    )
    manifest_path = save_manifest(finalized, output_path)
    save_split_metadata(
        manifest_path,
        finalized,
        seed=seed,
        fractions={
            "train": train_fraction,
            "validation": validation_fraction,
            "test": test_fraction,
        },
    )
    return manifest_path


def split_records(records: list[CaseRecord], split: str) -> list[CaseRecord]:
    """Return records belonging to one named split."""
    if split not in _SPLITS:
        raise ValueError(f"Unknown split: {split}")
    return [record for record in records if record.split == split]
