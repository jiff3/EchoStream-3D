"""Safe phase-correlation registration and adjacent-slice probability propagation."""

from __future__ import annotations

import warnings

import numpy as np
from scipy.ndimage import shift as ndi_shift
from skimage.registration import phase_cross_correlation

from echostream.types import PropagatedPrediction


class PhaseCorrelationPropagator:
    """Estimate bounded translations and propagate probabilities without wrapping."""

    def __init__(
        self,
        *,
        upsample_factor: int = 10,
        max_translation_pixels: float = 12.0,
        max_registration_error: float = 0.35,
        minimum_image_std: float = 0.001,
    ) -> None:
        """Store registration resolution and conservative validity thresholds."""
        if upsample_factor < 1:
            raise ValueError("upsample_factor must be positive")
        if max_translation_pixels <= 0:
            raise ValueError("max_translation_pixels must be positive")
        if not 0.0 <= max_registration_error <= 1.0:
            raise ValueError("max_registration_error must be in [0, 1]")
        if minimum_image_std < 0:
            raise ValueError("minimum_image_std must be non-negative")
        self.upsample_factor = upsample_factor
        self.max_translation_pixels = max_translation_pixels
        self.max_registration_error = max_registration_error
        self.minimum_image_std = minimum_image_std

    @staticmethod
    def _invalid(
        probability: np.ndarray, shape: tuple[int, ...] | None = None
    ) -> PropagatedPrediction:
        output_shape = shape if shape is not None and len(shape) == 2 else probability.shape
        if len(output_shape) != 2:
            output_shape = (1, 1)
        safe = np.zeros(output_shape, dtype=np.float32)
        if probability.shape == output_shape:
            safe = np.clip(
                np.nan_to_num(probability, nan=0.0, posinf=1.0, neginf=0.0),
                0.0,
                1.0,
            ).astype(np.float32)
        return PropagatedPrediction(safe, 0.0, 0.0, 1.0, False)

    def propagate(
        self,
        previous_image: np.ndarray,
        current_image: np.ndarray,
        previous_probability: np.ndarray,
    ) -> PropagatedPrediction:
        """Register adjacent images and shift the prior probability into current coordinates."""
        previous = np.asarray(previous_image)
        current = np.asarray(current_image)
        probability = np.asarray(previous_probability)
        if (
            previous.ndim != 2
            or current.ndim != 2
            or probability.ndim != 2
            or previous.shape != current.shape
            or probability.shape != previous.shape
        ):
            return self._invalid(probability, current.shape)
        if not (
            np.isfinite(previous).all()
            and np.isfinite(current).all()
            and np.isfinite(probability).all()
        ):
            return self._invalid(probability, current.shape)
        previous_float = previous.astype(np.float32, copy=False)
        current_float = current.astype(np.float32, copy=False)
        if (
            float(np.std(previous_float)) < self.minimum_image_std
            or float(np.std(current_float)) < self.minimum_image_std
        ):
            return self._invalid(probability, current.shape)
        try:
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore", RuntimeWarning)
                estimated_shift, _, _ = phase_cross_correlation(
                    current_float,
                    previous_float,
                    upsample_factor=self.upsample_factor,
                )
            shift_y, shift_x = float(estimated_shift[0]), float(estimated_shift[1])
            if not np.isfinite((shift_y, shift_x)).all():
                return self._invalid(probability, current.shape)
            if max(abs(shift_y), abs(shift_x)) > self.max_translation_pixels:
                return self._invalid(probability, current.shape)
            aligned_previous = ndi_shift(
                previous_float,
                shift=(shift_y, shift_x),
                order=1,
                mode="constant",
                cval=0.0,
                prefilter=False,
            )
            overlap = (
                ndi_shift(
                    np.ones(previous.shape, dtype=np.float32),
                    shift=(shift_y, shift_x),
                    order=0,
                    mode="constant",
                    cval=0.0,
                    prefilter=False,
                )
                > 0.5
            )
            if float(np.mean(overlap)) < 0.5 or not np.any(overlap):
                return self._invalid(probability, current.shape)
            registration_error = float(
                np.mean(np.abs(aligned_previous[overlap] - current_float[overlap]))
            )
            registration_error = float(np.clip(registration_error, 0.0, 1.0))
            if registration_error > self.max_registration_error:
                return PropagatedPrediction(
                    self._invalid(probability, current.shape).probability,
                    shift_y,
                    shift_x,
                    registration_error,
                    False,
                )
            propagated = ndi_shift(
                probability.astype(np.float32, copy=False),
                shift=(shift_y, shift_x),
                order=1,
                mode="constant",
                cval=0.0,
                prefilter=False,
            )
            return PropagatedPrediction(
                np.clip(propagated, 0.0, 1.0).astype(np.float32),
                shift_y,
                shift_x,
                registration_error,
                True,
            )
        except (TypeError, ValueError, FloatingPointError, RuntimeError):
            return self._invalid(probability, current.shape)


def estimate_translation(
    previous: np.ndarray, current: np.ndarray
) -> tuple[tuple[float, float], float]:
    """Estimate a safe default translation from a previous image to a current image."""
    probability = np.zeros_like(previous, dtype=np.float32)
    result = PhaseCorrelationPropagator().propagate(previous, current, probability)
    return (result.shift_y, result.shift_x), result.registration_error


def propagate_mask(
    previous_probability: np.ndarray,
    previous_image: np.ndarray,
    current_image: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Propagate a probability map with safe defaults for backward compatibility."""
    result = PhaseCorrelationPropagator().propagate(
        previous_image,
        current_image,
        previous_probability,
    )
    return result.probability, result.registration_error
