"""Deterministic streaming corruptions, fixed schedules, and combined profiles."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.ndimage import shift as ndi_shift

from echostream.config import CorruptionScheduleEntry, CorruptionSimulationSettings

AVAILABLE_CORRUPTIONS = (
    "speckle",
    "gaussian_noise",
    "gaussian_blur",
    "gain",
    "gamma",
    "horizontal_translation",
    "vertical_translation",
    "rectangular_shadow",
    "wedge_shadow",
    "pixel_dropout",
    "missing_horizontal_bands",
    "missing_vertical_bands",
    "slice_dropout",
    "intensity_clipping",
)

CORRUPTION_PROFILES: dict[str, tuple[str, ...]] = {
    "none": (),
    "noise": ("speckle", "gaussian_noise"),
    "motion": ("horizontal_translation", "vertical_translation"),
    "shadow": ("rectangular_shadow", "wedge_shadow"),
    "dropout": ("pixel_dropout", "missing_horizontal_bands", "missing_vertical_bands"),
    "mixed": AVAILABLE_CORRUPTIONS,
}


@dataclass(frozen=True)
class CorruptionResult:
    """One observed window and its ordered, human-readable corruption trace."""

    observed_window: np.ndarray
    applied_corruptions: tuple[str, ...]


def _translation(image: np.ndarray, shift_y: float, shift_x: float) -> np.ndarray:
    result: np.ndarray = np.asarray(
        ndi_shift(
            image,
            shift=(shift_y, shift_x),
            order=1,
            mode="constant",
            cval=0.0,
            prefilter=False,
        ),
        dtype=np.float32,
    )
    return result


def corrupt_image(
    image: np.ndarray,
    mode: str,
    severity: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply one normalized corruption without modifying or wrapping the input image."""
    if image.ndim != 2:
        raise ValueError("Corruption input must be a two-dimensional image")
    if not 0.0 <= severity <= 1.0:
        raise ValueError("severity must be in [0, 1]")
    clean = np.clip(
        np.nan_to_num(image.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0),
        0.0,
        1.0,
    )
    output: np.ndarray
    if mode == "gaussian_noise":
        output = clean + rng.normal(0.0, severity * 0.35, clean.shape)
    elif mode == "speckle":
        output = clean * (1.0 + rng.normal(0.0, severity * 0.55, clean.shape))
    elif mode in {"pixel_dropout", "dropout"}:
        output = clean.copy()
        output[rng.random(clean.shape) < severity * 0.45] = 0.0
    elif mode in {"rectangular_shadow", "shadow"}:
        output = clean.copy()
        width = max(1, int(clean.shape[1] * (0.08 + 0.32 * severity)))
        start_x = int(rng.integers(0, max(1, clean.shape[1] - width + 1)))
        start_y = int(rng.integers(0, max(1, clean.shape[0] // 2)))
        output[start_y:, start_x : start_x + width] *= 1.0 - 0.95 * severity
    elif mode == "wedge_shadow":
        output = clean.copy()
        height, width = clean.shape
        apex_y = int(rng.integers(0, max(1, height // 3)))
        apex_x = int(rng.integers(0, width))
        maximum_half_width = max(1, int(width * (0.05 + 0.30 * severity)))
        for row in range(apex_y, height):
            fraction = (row - apex_y + 1) / max(height - apex_y, 1)
            half_width = max(1, int(maximum_half_width * fraction))
            left = max(0, apex_x - half_width)
            right = min(width, apex_x + half_width + 1)
            output[row, left:right] *= 1.0 - 0.95 * severity
    elif mode in {"gaussian_blur", "blur"}:
        output = gaussian_filter(clean, sigma=0.4 + 3.0 * severity)
    elif mode == "gain":
        direction = -1.0 if rng.random() < 0.5 else 1.0
        output = clean * (1.0 + direction * 0.8 * severity)
    elif mode == "gamma":
        gamma = 1.0 + severity * 1.5
        if rng.random() < 0.5:
            gamma = 1.0 / gamma
        output = np.power(clean, gamma)
    elif mode == "horizontal_translation":
        displacement = max(1, round(clean.shape[1] * 0.20 * severity))
        displacement *= -1 if rng.random() < 0.5 else 1
        output = _translation(clean, 0.0, float(displacement))
    elif mode == "vertical_translation":
        displacement = max(1, round(clean.shape[0] * 0.20 * severity))
        displacement *= -1 if rng.random() < 0.5 else 1
        output = _translation(clean, float(displacement), 0.0)
    elif mode == "missing_horizontal_bands":
        output = clean.copy()
        count = max(1, round(1 + severity * 4))
        thickness = max(1, round(1 + severity * clean.shape[0] * 0.05))
        for _ in range(count):
            start = int(rng.integers(0, max(1, clean.shape[0] - thickness + 1)))
            output[start : start + thickness] = 0.0
    elif mode == "missing_vertical_bands":
        output = clean.copy()
        count = max(1, round(1 + severity * 4))
        thickness = max(1, round(1 + severity * clean.shape[1] * 0.05))
        for _ in range(count):
            start = int(rng.integers(0, max(1, clean.shape[1] - thickness + 1)))
            output[:, start : start + thickness] = 0.0
    elif mode == "slice_dropout":
        output = np.zeros_like(clean)
    elif mode == "intensity_clipping":
        lower = severity * 0.20
        upper = 1.0 - severity * 0.20
        output = np.clip(clean, lower, upper)
    else:
        raise ValueError(
            f"Unknown corruption mode: {mode}. Supported modes: {', '.join(AVAILABLE_CORRUPTIONS)}"
        )
    return np.clip(output, 0.0, 1.0).astype(np.float32)


class StreamingCorruptionEngine:
    """Apply reproducible random profiles or explicit per-slice corruption schedules."""

    def __init__(
        self,
        settings: CorruptionSimulationSettings,
        *,
        seed: int,
        profile: str | None = None,
        fixed_schedule: tuple[CorruptionScheduleEntry, ...] | None = None,
    ) -> None:
        """Store corruption policy and initialize a deterministic random stream."""
        selected_profile = settings.profile if profile is None else profile
        if selected_profile not in CORRUPTION_PROFILES:
            raise ValueError(
                f"Unknown corruption profile {selected_profile!r}; expected one of "
                f"{', '.join(CORRUPTION_PROFILES)}"
            )
        self.settings = settings
        self.seed = seed
        self.profile = selected_profile
        self.fixed_schedule = settings.fixed_schedule if fixed_schedule is None else fixed_schedule
        self._rng = np.random.default_rng(seed)

    def reset(self) -> None:
        """Restart the random schedule so another iteration produces identical frames."""
        self._rng = np.random.default_rng(self.seed)

    def _scheduled_modes(self, slice_index: int) -> list[tuple[str, float]]:
        if self.profile == "none" or not self.settings.enabled:
            return []
        fixed = [
            (entry.mode, entry.severity)
            for entry in self.fixed_schedule
            if entry.slice_index == slice_index
        ]
        if fixed:
            return fixed
        if self._rng.random() >= self.settings.probability:
            return []
        candidates = CORRUPTION_PROFILES[self.profile]
        if self.profile == "mixed":
            maximum = min(self.settings.combined_max_corruptions, len(candidates))
            minimum = min(self.settings.combined_min_corruptions, maximum)
            count = int(self._rng.integers(minimum, maximum + 1))
            selected = [str(value) for value in self._rng.choice(candidates, count, replace=False)]
        else:
            selected = list(candidates)
        return [
            (
                mode,
                float(
                    self._rng.uniform(
                        self.settings.severity_min,
                        self.settings.severity_max,
                    )
                ),
            )
            for mode in selected
        ]

    def apply(self, clean_window: np.ndarray, slice_index: int) -> CorruptionResult:
        """Apply one deterministic frame schedule consistently across all window slices."""
        if clean_window.ndim != 3:
            raise ValueError("Streaming corruption expects a [window, height, width] array")
        modes = self._scheduled_modes(slice_index)
        observed = clean_window.astype(np.float32, copy=True)
        applied: list[str] = []
        for mode, severity in modes:
            mode_seed = int(self._rng.integers(0, 2**32 - 1))
            observed = np.stack(
                [
                    corrupt_image(image, mode, severity, np.random.default_rng(mode_seed))
                    for image in observed
                ]
            ).astype(np.float32)
            applied.append(f"{mode}(severity={severity:.3f})")
        return CorruptionResult(np.clip(observed, 0.0, 1.0), tuple(applied))
