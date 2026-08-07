"""Deterministic no-reference quality assessment for normalized ultrasound slices."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, laplace, uniform_filter

from echostream.config import QualityAssessmentSettings
from echostream.types import QualityMetrics


class ImageQualityAssessor:
    """Measure inexpensive image diagnostics and combine them into an auditable score."""

    def __init__(self, settings: QualityAssessmentSettings | None = None) -> None:
        """Store validated quality-score targets, tolerances, and weights."""
        self.settings = settings or QualityAssessmentSettings()

    def assess(
        self,
        image: np.ndarray,
        previous_image: np.ndarray | None = None,
    ) -> QualityMetrics:
        """Return individual slice-quality measurements and a deterministic score in [0, 1]."""
        if image.ndim != 2:
            raise ValueError(f"Quality assessment expects a 2D slice, got {image.shape}")
        settings = self.settings
        clean = np.clip(
            np.nan_to_num(image.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0),
            0.0,
            1.0,
        )
        intensity_std = float(np.std(clean))
        lower, upper = np.percentile(clean, (5.0, 95.0))
        percentile_contrast = float(upper - lower)
        gradient_y, gradient_x = np.gradient(clean)
        gradient = np.hypot(gradient_y, gradient_x)
        mean_gradient = float(np.mean(gradient))
        edge_density = float(np.mean(gradient >= settings.edge_threshold))
        dark_fraction = float(np.mean(clean <= settings.dark_pixel_threshold))
        saturated_fraction = float(
            np.mean(
                (clean <= settings.saturated_low_threshold)
                | (clean >= settings.saturated_high_threshold)
            )
        )
        local_mean = uniform_filter(clean, size=7, mode="nearest")
        local_square_mean = uniform_filter(clean * clean, size=7, mode="nearest")
        local_std = np.sqrt(np.maximum(local_square_mean - local_mean * local_mean, 0.0))
        near_constant_fraction = float(np.mean(local_std <= settings.near_constant_std_threshold))
        row_range = np.ptp(clean, axis=1)
        column_range = np.ptp(clean, axis=0)
        missing_rows = (row_range <= settings.missing_line_range_threshold) & (
            np.mean(clean, axis=1) <= settings.missing_line_mean_threshold
        )
        missing_columns = (column_range <= settings.missing_line_range_threshold) & (
            np.mean(clean, axis=0) <= settings.missing_line_mean_threshold
        )
        missing_row_fraction = float(np.mean(missing_rows))
        missing_column_fraction = float(np.mean(missing_columns))
        residual = clean - gaussian_filter(clean, sigma=1.0)
        speckle = float(np.std(residual)) if settings.compute_speckle else None
        if previous_image is None:
            difference = 0.0
        elif previous_image.shape != clean.shape:
            difference = 1.0
        else:
            previous = np.clip(
                np.nan_to_num(
                    previous_image.astype(np.float32),
                    nan=0.0,
                    posinf=1.0,
                    neginf=0.0,
                ),
                0.0,
                1.0,
            )
            difference = float(np.mean(np.abs(clean - previous)))
        laplacian_variance = float(np.var(laplace(clean)))
        sharpness = laplacian_variance / (laplacian_variance + settings.blur_scale)
        intensity_score = float(np.clip(intensity_std / settings.intensity_std_target, 0.0, 1.0))
        contrast_score = float(
            np.clip(percentile_contrast / settings.percentile_contrast_target, 0.0, 1.0)
        )
        gradient_score = float(np.clip(mean_gradient / settings.gradient_target, 0.0, 1.0))
        edge_score = float(np.clip(edge_density / settings.edge_density_target, 0.0, 1.0))
        structure_score = 0.5 * gradient_score + 0.5 * edge_score
        noise_score = (
            1.0
            if speckle is None
            else float(np.clip(1.0 - speckle / settings.noise_scale, 0.0, 1.0))
        )
        dark_score = float(np.clip(1.0 - dark_fraction / settings.dropout_tolerance, 0.0, 1.0))
        saturation_score = float(
            np.clip(1.0 - saturated_fraction / settings.saturation_tolerance, 0.0, 1.0)
        )
        constant_score = float(
            np.clip(1.0 - near_constant_fraction / settings.near_constant_tolerance, 0.0, 1.0)
        )
        missing_fraction = max(missing_row_fraction, missing_column_fraction)
        missing_score = float(
            np.clip(1.0 - missing_fraction / settings.missing_line_tolerance, 0.0, 1.0)
        )
        integrity_score = float(
            np.mean([dark_score, saturation_score, constant_score, missing_score])
        )
        weighted_score = (
            settings.intensity_weight * intensity_score
            + settings.contrast_weight * contrast_score
            + settings.structure_weight * structure_score
            + settings.noise_weight * noise_score
            + settings.integrity_weight * integrity_score
        )
        score = float(np.clip(weighted_score * (0.55 + 0.45 * noise_score), 0.0, 1.0))
        return QualityMetrics(
            score=score,
            sharpness=float(sharpness),
            noise=0.0 if speckle is None else speckle,
            saturation=saturated_fraction,
            dropout=dark_fraction,
            temporal_change=difference,
            intensity_std=intensity_std,
            percentile_contrast=percentile_contrast,
            mean_gradient_magnitude=mean_gradient,
            edge_density=edge_density,
            dark_pixel_fraction=dark_fraction,
            saturated_pixel_fraction=saturated_fraction,
            near_constant_region_fraction=near_constant_fraction,
            difference_from_previous=difference,
            missing_row_fraction=missing_row_fraction,
            missing_column_fraction=missing_column_fraction,
            speckle_estimate=speckle,
        )


def assess_quality(
    image: np.ndarray,
    settings: QualityAssessmentSettings,
    previous_image: np.ndarray | None = None,
) -> QualityMetrics:
    """Assess one image with the functional API retained for stream consumers."""
    return ImageQualityAssessor(settings).assess(image, previous_image)
