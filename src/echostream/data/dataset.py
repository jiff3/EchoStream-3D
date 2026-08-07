"""Lazy LRU-cached slice windows, sampling weights, and consistent augmentation."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, TypedDict, cast

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from scipy.ndimage import rotate as ndi_rotate
from scipy.ndimage import shift as ndi_shift
from torch.utils.data import Dataset

from echostream.config import AugmentationSettings
from echostream.types import CaseRecord, StreamFrame


class SliceSample(TypedDict):
    """Structured slice-window sample returned by `SliceWindowDataset`."""

    image: torch.Tensor
    target: torch.Tensor
    case_id: str
    slice_index: int


def make_slice_window(
    volume: np.ndarray,
    index: int,
    window_size: int,
    padding_mode: str = "reflect",
) -> np.ndarray:
    """Extract an odd window with reflection or edge padding at volume boundaries."""
    if volume.ndim != 3:
        raise ValueError(f"Expected [slices, height, width], got {volume.shape}")
    if window_size < 1 or window_size % 2 == 0:
        raise ValueError("window_size must be a positive odd integer")
    if padding_mode not in {"reflect", "edge"}:
        raise ValueError("padding_mode must be 'reflect' or 'edge'")
    if not 0 <= index < volume.shape[0]:
        raise IndexError(index)
    radius = window_size // 2
    effective_mode = cast(
        Literal["edge", "reflect"],
        "edge" if volume.shape[0] == 1 else padding_mode,
    )
    padded = np.pad(volume, ((radius, radius), (0, 0), (0, 0)), mode=effective_mode)
    return np.asarray(padded[index : index + window_size], dtype=np.float32)


def load_processed_case(
    path: str | Path,
    *,
    mmap: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Load one processed archive, requesting memory mapping where supported."""
    with np.load(
        Path(path),
        mmap_mode="r" if mmap else None,
        allow_pickle=False,
    ) as archive:
        image = np.asarray(archive["image"], dtype=np.float32)
        mask_key = "mask" if "mask" in archive.files else "label"
        mask = np.asarray(archive[mask_key], dtype=np.uint8)
    if image.shape != mask.shape or image.ndim != 3:
        raise ValueError(f"Invalid processed case shapes: image={image.shape}, mask={mask.shape}")
    return image, mask


def augment_slice_window(
    window: np.ndarray,
    target: np.ndarray,
    settings: AugmentationSettings,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply one set of geometric and intensity parameters across a full window."""
    if window.ndim != 3 or target.ndim != 2 or window.shape[1:] != target.shape:
        raise ValueError("window must be [C, H, W] and target must match [H, W]")
    augmented = window.astype(np.float32, copy=True)
    augmented_target = target.astype(np.uint8, copy=True)
    if rng.random() < settings.horizontal_flip_probability:
        augmented = np.flip(augmented, axis=2).copy()
        augmented_target = np.flip(augmented_target, axis=1).copy()
    if settings.max_translation_pixels and rng.random() < settings.translation_probability:
        offset_y = int(
            rng.integers(-settings.max_translation_pixels, settings.max_translation_pixels + 1)
        )
        offset_x = int(
            rng.integers(-settings.max_translation_pixels, settings.max_translation_pixels + 1)
        )
        augmented = ndi_shift(
            augmented,
            shift=(0, offset_y, offset_x),
            order=1,
            mode="nearest",
            prefilter=False,
        ).astype(np.float32)
        augmented_target = ndi_shift(
            augmented_target,
            shift=(offset_y, offset_x),
            order=0,
            mode="nearest",
            prefilter=False,
        ).astype(np.uint8)
    if settings.max_rotation_degrees and rng.random() < settings.rotation_probability:
        angle = float(rng.uniform(-settings.max_rotation_degrees, settings.max_rotation_degrees))
        augmented = ndi_rotate(
            augmented,
            angle,
            axes=(1, 2),
            reshape=False,
            order=1,
            mode="nearest",
            prefilter=False,
        ).astype(np.float32)
        augmented_target = ndi_rotate(
            augmented_target,
            angle,
            axes=(0, 1),
            reshape=False,
            order=0,
            mode="nearest",
            prefilter=False,
        ).astype(np.uint8)
    if rng.random() < settings.gain_probability:
        augmented *= float(rng.uniform(settings.gain_min, settings.gain_max))
    if settings.gaussian_noise_std and rng.random() < settings.gaussian_noise_probability:
        shared_noise = rng.normal(
            0.0,
            settings.gaussian_noise_std,
            augmented.shape[1:],
        ).astype(np.float32)
        augmented += shared_noise[None]
    if settings.blur_sigma and rng.random() < settings.blur_probability:
        augmented = gaussian_filter(
            augmented,
            sigma=(0.0, settings.blur_sigma, settings.blur_sigma),
        ).astype(np.float32)
    return np.clip(augmented, 0.0, 1.0), np.rint(augmented_target).astype(np.uint8)


class SliceWindowDataset(Dataset[SliceSample]):
    """Lazy dataset of structured 2.5D windows and center-slice targets."""

    def __init__(
        self,
        records: Sequence[CaseRecord],
        window_size: int,
        cache_in_memory: bool = False,
        augment: bool = False,
        *,
        case_cache_size: int = 2,
        padding_mode: str = "reflect",
        augmentation_settings: AugmentationSettings | None = None,
        binary: bool = True,
        min_foreground_pixels: int = 1,
    ) -> None:
        """Index slices without preloading cases and configure a bounded LRU cache."""
        if not records:
            raise ValueError("SliceWindowDataset requires at least one case")
        if case_cache_size < 0:
            raise ValueError("case_cache_size must be non-negative")
        if min_foreground_pixels < 1:
            raise ValueError("min_foreground_pixels must be positive")
        self.records = tuple(records)
        self.window_size = window_size
        self.augment = augment
        self.padding_mode = padding_mode
        self.augmentation_settings = augmentation_settings or AugmentationSettings()
        self.binary = binary
        self.case_cache_size = len(records) if cache_in_memory else case_cache_size
        self._cache: OrderedDict[Path, tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self._samples: list[tuple[int, int]] = []
        self.foreground: list[bool] = []
        for record_index, record in enumerate(self.records):
            image, mask = load_processed_case(record.image_path, mmap=True)
            for slice_index in range(image.shape[0]):
                self._samples.append((record_index, slice_index))
                self.foreground.append(
                    int(np.count_nonzero(mask[slice_index])) >= min_foreground_pixels
                )

    def __len__(self) -> int:
        """Return the total number of indexed center slices."""
        return len(self._samples)

    def _load(self, record: CaseRecord) -> tuple[np.ndarray, np.ndarray]:
        if record.image_path in self._cache:
            values = self._cache.pop(record.image_path)
            self._cache[record.image_path] = values
            return values
        values = load_processed_case(record.image_path, mmap=True)
        if self.case_cache_size:
            self._cache[record.image_path] = values
            while len(self._cache) > self.case_cache_size:
                self._cache.popitem(last=False)
        return values

    def sampling_weights(self, foreground_probability: float) -> list[float]:
        """Return per-slice weights targeting a foreground draw probability."""
        if not 0.0 <= foreground_probability <= 1.0:
            raise ValueError("foreground_probability must be in [0, 1]")
        foreground_count = sum(self.foreground)
        background_count = len(self) - foreground_count
        if foreground_count == 0 or background_count == 0:
            return [1.0 / len(self)] * len(self)
        return [
            foreground_probability / foreground_count
            if foreground
            else (1.0 - foreground_probability) / background_count
            for foreground in self.foreground
        ]

    def __getitem__(self, item: int) -> SliceSample:
        """Return image, target, case ID, and center-slice index."""
        record_index, slice_index = self._samples[item]
        record = self.records[record_index]
        image, mask = self._load(record)
        window = make_slice_window(
            image,
            slice_index,
            self.window_size,
            self.padding_mode,
        ).copy()
        target = mask[slice_index].copy()
        if self.augment:
            random_seed = int(torch.randint(0, 2**31 - 1, (1,)).item())
            window, target = augment_slice_window(
                window,
                target,
                self.augmentation_settings,
                np.random.default_rng(random_seed),
            )
        target_tensor = (
            torch.from_numpy(target.astype(np.float32, copy=False)[None])
            if self.binary
            else torch.from_numpy(target.astype(np.int64, copy=False)[None])
        )
        return {
            "image": torch.from_numpy(window.astype(np.float32, copy=False)),
            "target": target_tensor,
            "case_id": record.case_id,
            "slice_index": slice_index,
        }


def volume_to_frames(
    case_id: str,
    volume: np.ndarray,
    window_size: int,
    mask: np.ndarray | None = None,
    padding_mode: str = "reflect",
) -> list[StreamFrame]:
    """Convert a preprocessed volume into an ordered list of stream frames."""
    if mask is not None and mask.shape != volume.shape:
        raise ValueError("Reference mask must have the same shape as the volume")
    frames: list[StreamFrame] = []
    for index in range(volume.shape[0]):
        reference = None if mask is None else mask[index].astype(bool)
        frames.append(
            StreamFrame(
                case_id=case_id,
                index=index,
                image=volume[index].astype(np.float32, copy=False),
                window=make_slice_window(volume, index, window_size, padding_mode),
                reference_mask=reference,
            )
        )
    return frames
