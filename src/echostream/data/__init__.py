"""Data generation, manifest, preprocessing, and slice-window utilities."""

from echostream.data.dataset import (
    SliceSample,
    SliceWindowDataset,
    augment_slice_window,
    volume_to_frames,
)
from echostream.data.manifest import (
    assign_patient_splits,
    load_manifest,
    save_manifest,
    scan_raw_directory,
    validate_manifest_records,
)
from echostream.data.preprocessing import preprocess_dataset
from echostream.data.synthetic import generate_synthetic_dataset

__all__ = [
    "SliceSample",
    "SliceWindowDataset",
    "assign_patient_splits",
    "augment_slice_window",
    "generate_synthetic_dataset",
    "load_manifest",
    "preprocess_dataset",
    "save_manifest",
    "scan_raw_directory",
    "validate_manifest_records",
    "volume_to_frames",
]
