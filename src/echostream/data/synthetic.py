"""Deterministic synthetic ultrasound-like demonstration volume generation."""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import gaussian_filter

from echostream.config import EchoStreamConfig
from echostream.data.manifest import finalize_manifest
from echostream.types import CaseRecord


def _irregular_structure_mask(
    height: int,
    width: int,
    depth: int,
    rng: np.random.Generator,
) -> np.ndarray:
    yy, xx = np.mgrid[:height, :width]
    structure = np.zeros((height, width, depth), dtype=bool)
    center_x = rng.uniform(0.30, 0.70) * width
    center_y = rng.uniform(0.25, 0.68) * height
    center_z = rng.uniform(0.35, 0.65) * depth
    radius_x = rng.uniform(0.08, 0.18) * width
    radius_y = rng.uniform(0.07, 0.16) * height
    radius_z = rng.uniform(0.18, 0.38) * depth
    phase = rng.uniform(0.0, 2.0 * np.pi)
    lobes = int(rng.integers(2, 6))
    drift_x = rng.uniform(-0.06, 0.06) * width
    drift_y = rng.uniform(-0.04, 0.04) * height
    for z_index in range(depth):
        axial = (z_index - center_z) / radius_z
        if abs(axial) >= 1.0:
            continue
        taper = np.sqrt(max(0.0, 1.0 - axial**2))
        motion_phase = 2.0 * np.pi * z_index / max(depth - 1, 1)
        moving_x = center_x + drift_x * axial + 1.5 * np.sin(motion_phase + phase)
        moving_y = center_y + drift_y * axial + 1.0 * np.cos(motion_phase + phase)
        normalized_x = (xx - moving_x) / max(radius_x * taper, 1.0)
        normalized_y = (yy - moving_y) / max(radius_y * taper, 1.0)
        distance = normalized_x**2 + normalized_y**2
        angle = np.arctan2(normalized_y, normalized_x)
        irregular_boundary = 1.0 + 0.10 * np.sin(lobes * angle + phase + 0.2 * z_index)
        structure[..., z_index] = distance <= irregular_boundary
    return structure


def create_synthetic_case(
    height: int,
    width: int,
    depth: int,
    rng: np.random.Generator,
    *,
    acoustic_shadow: bool = True,
    signal_dropout: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Create one ultrasound-like demonstration volume and matching binary mask."""
    if min(height, width, depth) < 5:
        raise ValueError("Synthetic dimensions must each be at least 5")
    shape = (height, width, depth)
    correlated = gaussian_filter(
        rng.normal(0.0, 1.0, shape).astype(np.float32),
        sigma=(height / 32.0, width / 32.0, 1.2),
    )
    correlated -= float(correlated.min())
    correlated /= max(float(np.ptp(correlated)), 1e-6)
    depth_attenuation = np.exp(-2.2 * np.linspace(0.0, 1.0, height, dtype=np.float32))
    anatomical_background = 0.10 + 0.28 * depth_attenuation[:, None, None] + 0.18 * correlated

    label = np.zeros(shape, dtype=bool)
    for _ in range(int(rng.integers(1, 4))):
        label |= _irregular_structure_mask(height, width, depth, rng)
    soft_foreground = gaussian_filter(label.astype(np.float32), sigma=(1.0, 1.0, 0.45))
    image = anatomical_background + rng.uniform(0.20, 0.38) * soft_foreground

    speckle_field = rng.rayleigh(scale=0.55, size=shape).astype(np.float32)
    speckle_field = gaussian_filter(speckle_field, sigma=(0.25, 0.25, 0.0))
    speckle_field /= max(float(np.mean(speckle_field)), 1e-6)
    image *= 0.62 + 0.38 * speckle_field
    image *= rng.uniform(0.82, 1.20)

    if acoustic_shadow and rng.random() < 0.55:
        center = int(rng.integers(width // 5, max(width // 5 + 1, 4 * width // 5)))
        half_width = int(rng.integers(max(2, width // 24), max(3, width // 10)))
        shadow_start = int(rng.integers(height // 3, max(height // 3 + 1, 2 * height // 3)))
        left, right = max(0, center - half_width), min(width, center + half_width)
        ramp = np.linspace(0.55, 0.18, height - shadow_start, dtype=np.float32)[:, None, None]
        image[shadow_start:, left:right, :] *= ramp

    if signal_dropout and rng.random() < 0.40:
        dropout_height = int(rng.integers(max(2, height // 16), max(3, height // 7)))
        dropout_width = int(rng.integers(max(2, width // 16), max(3, width // 6)))
        top = int(rng.integers(0, max(1, height - dropout_height)))
        left = int(rng.integers(0, max(1, width - dropout_width)))
        z_start = int(rng.integers(0, max(1, depth - 2)))
        z_count = int(rng.integers(1, min(5, depth - z_start) + 1))
        image[
            top : top + dropout_height,
            left : left + dropout_width,
            z_start : z_start + z_count,
        ] *= rng.uniform(0.0, 0.15)

    image = gaussian_filter(image, sigma=(0.65, 0.65, 0.20))
    image -= float(image.min())
    image /= max(float(image.max()), 1e-6)
    return np.clip(image, 0.0, 1.0).astype(np.float32), label.astype(np.uint8)


def generate_synthetic_dataset(
    config: EchoStreamConfig,
    output_directory: str | Path | None = None,
) -> Path:
    """Generate case directories and a deterministic patient-level manifest."""
    raw_dir = (
        config.paths.resolve(config.paths.raw_data)
        if output_directory is None
        else Path(output_directory).expanduser().resolve()
    )
    manifest_dir = config.paths.resolve(config.paths.manifests)
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(config.seed)
    records: list[CaseRecord] = []
    for index in range(config.data.synthetic_cases):
        case_id = f"case_{index + 1:04d}"
        depth = (
            config.data.slices_per_case
            if config.data.slices_per_case is not None
            else int(
                rng.integers(
                    config.data.synthetic_min_depth,
                    config.data.synthetic_max_depth + 1,
                )
            )
        )
        image, label = create_synthetic_case(
            config.data.image_height,
            config.data.image_width,
            depth,
            rng,
        )
        case_dir = raw_dir / case_id
        case_dir.mkdir(parents=True, exist_ok=True)
        image_path = case_dir / "image.nii.gz"
        label_path = case_dir / "label.nii.gz"
        spacing = (
            float(rng.uniform(0.45, 0.70)),
            float(rng.uniform(0.45, 0.70)),
            float(rng.uniform(0.80, 1.40)),
        )
        affine = np.diag([*spacing, 1.0]).astype(np.float32)
        nib.save(
            nib.Nifti1Image(image, affine),
            image_path,
        )
        nib.save(
            nib.Nifti1Image(label, affine),
            label_path,
        )
        records.append(
            CaseRecord(
                case_id=case_id,
                patient_id=case_id,
                image_path=image_path.resolve(),
                mask_path=label_path.resolve(),
                split="",
                slice_axis=2,
            )
        )
    return finalize_manifest(
        records,
        manifest_dir / config.data.manifest_name,
        train_fraction=config.data.train_fraction,
        validation_fraction=config.data.validation_fraction,
        test_fraction=config.data.test_fraction,
        seed=config.seed,
    )
