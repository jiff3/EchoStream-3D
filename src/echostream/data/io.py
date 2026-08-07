"""NIfTI and NumPy volume loading shared by ingestion and preprocessing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import nibabel as nib
import numpy as np


@dataclass(frozen=True)
class LoadedVolume:
    """One loaded array with optional physical-space metadata."""

    array: np.ndarray
    spacing: tuple[float, float, float] | None
    affine: np.ndarray | None


def _npz_key(archive: Any, kind: Literal["image", "label"]) -> str:
    candidates = (
        ("image", "volume", "arr_0") if kind == "image" else ("label", "mask", "target", "arr_0")
    )
    for candidate in candidates:
        if candidate in archive.files:
            return candidate
    raise ValueError(f"NPZ archive has no {kind} array; expected one of {', '.join(candidates)}")


def load_volume(
    path: str | Path,
    kind: Literal["image", "label"],
    *,
    mmap: bool = True,
) -> LoadedVolume:
    """Load a 3D NIfTI, NPZ, or NPY volume and available spatial metadata."""
    volume_path = Path(path).expanduser().resolve()
    if not volume_path.is_file():
        raise FileNotFoundError(f"Volume does not exist: {volume_path}")
    name = volume_path.name.lower()
    if name.endswith((".nii", ".nii.gz")):
        nifti = cast(Any, nib.load(volume_path, mmap=mmap))
        array = np.asanyarray(nifti.dataobj)
        if array.ndim != 3:
            return LoadedVolume(np.asarray(array), None, None)
        zooms = nifti.header.get_zooms()
        spacing = (float(zooms[0]), float(zooms[1]), float(zooms[2]))
        return LoadedVolume(np.asarray(array), spacing, np.asarray(nifti.affine, dtype=np.float32))
    if name.endswith(".npz"):
        with np.load(volume_path, mmap_mode="r" if mmap else None, allow_pickle=False) as archive:
            key = _npz_key(archive, kind)
            return LoadedVolume(np.asarray(archive[key]), None, None)
    if name.endswith(".npy"):
        array = np.load(volume_path, mmap_mode="r" if mmap else None, allow_pickle=False)
        return LoadedVolume(np.asarray(array), None, None)
    raise ValueError(
        f"Unsupported volume format for {volume_path}; expected .nii, .nii.gz, .npz, or .npy"
    )


def inspect_volume_shape(path: str | Path, kind: Literal["image", "label"]) -> tuple[int, ...]:
    """Read a volume shape with lazy headers or memory mapping where supported."""
    volume_path = Path(path).expanduser().resolve()
    if not volume_path.is_file():
        raise FileNotFoundError(f"Volume does not exist: {volume_path}")
    if volume_path.name.lower().endswith((".nii", ".nii.gz")):
        nifti = cast(Any, nib.load(volume_path, mmap=True))
        return tuple(int(value) for value in nifti.shape)
    loaded = load_volume(volume_path, kind, mmap=True)
    return tuple(int(value) for value in loaded.array.shape)
