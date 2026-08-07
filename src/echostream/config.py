"""Typed YAML configuration loading and validation."""

from __future__ import annotations

from dataclasses import MISSING, dataclass, fields
from pathlib import Path
from types import UnionType
from typing import Any, TypeVar, Union, cast, get_args, get_origin, get_type_hints

import yaml


class ConfigurationError(ValueError):
    """Raised when a configuration file is missing, malformed, or invalid."""


@dataclass(frozen=True)
class ProjectPaths:
    """Repository-relative locations for data and generated artifacts."""

    root: str = "."
    raw_data: str = "data/raw"
    processed_data: str = "data/processed"
    manifests: str = "data/manifests"
    artifacts: str = "artifacts"

    def resolve(self, value: str) -> Path:
        """Resolve a configured path against the configured project root."""
        path = Path(value)
        return path if path.is_absolute() else Path(self.root).resolve() / path


@dataclass(frozen=True)
class DatasetSettings:
    """Dataset discovery, splitting, sampling, and loading settings."""

    manifest_name: str = "cases.csv"
    synthetic_cases: int = 8
    slices_per_case: int | None = None
    synthetic_min_depth: int = 32
    synthetic_max_depth: int = 48
    window_size: int = 5
    image_height: int = 128
    image_width: int = 128
    foreground_sampling_probability: float = 0.70
    num_workers: int = 0
    cache_in_memory: bool = False
    case_cache_size: int = 2
    window_padding: str = "reflect"
    split_strategy: str = "patient"
    train_fraction: float = 0.70
    validation_fraction: float = 0.15
    test_fraction: float = 0.15


@dataclass(frozen=True)
class PreprocessingSettings:
    """Volume normalization, resizing, and mask preparation settings."""

    lower_percentile: float = 0.5
    upper_percentile: float = 99.5
    normalize_mean: float = 0.5
    normalize_std: float = 0.25
    mask_threshold: float = 0.5
    min_foreground_pixels: int = 16
    maximum_depth: int | None = None
    store_float16: bool = True
    overwrite: bool = False
    processed_size_warning_gb: float = 20.0


@dataclass(frozen=True)
class AugmentationSettings:
    """Lightweight spatially consistent slice-window augmentation settings."""

    horizontal_flip_probability: float = 0.5
    translation_probability: float = 0.25
    max_translation_pixels: int = 4
    rotation_probability: float = 0.25
    max_rotation_degrees: float = 7.0
    gain_probability: float = 0.25
    gain_min: float = 0.90
    gain_max: float = 1.10
    gaussian_noise_probability: float = 0.20
    gaussian_noise_std: float = 0.02
    blur_probability: float = 0.15
    blur_sigma: float = 0.6


@dataclass(frozen=True)
class SegmentationModelSettings:
    """Compact 2.5D U-Net architecture settings."""

    base_channels: int = 16
    dropout: float = 0.10
    num_classes: int = 1
    max_parameters: int = 5_000_000
    class_names: tuple[str, ...] = ("background", "foreground")


@dataclass(frozen=True)
class SegmentationTrainingSettings:
    """Optimization settings for the primary segmentation network."""

    batch_size: int = 2
    epochs: int = 20
    learning_rate: float = 0.0003
    weight_decay: float = 0.00001
    early_stopping_patience: int = 5
    gradient_clip_norm: float = 1.0
    foreground_loss_weight: float = 1.0
    augment: bool = True
    cosine_schedule: bool = True
    mixed_precision: bool = True
    validation_visualizations: int = 3


@dataclass(frozen=True)
class RefinementModelSettings:
    """Lightweight propagated-mask refinement network settings."""

    channels: int = 8
    depth: int = 3
    dropout: float = 0.05
    max_parameters: int = 250_000


@dataclass(frozen=True)
class RefinementTrainingSettings:
    """Optimization and propagation-perturbation settings for the refiner."""

    batch_size: int = 4
    epochs: int = 10
    learning_rate: float = 0.0005
    weight_decay: float = 0.00001
    early_stopping_patience: int = 3
    gradient_clip_norm: float = 1.0
    max_mask_shift: int = 3
    cosine_schedule: bool = True
    mixed_precision: bool = True
    validation_visualizations: int = 3
    translation_probability: float = 0.75
    dilation_probability: float = 0.25
    erosion_probability: float = 0.25
    boundary_noise_probability: float = 0.35
    boundary_flip_fraction: float = 0.12
    holes_probability: float = 0.25
    removed_components_probability: float = 0.15
    false_positive_probability: float = 0.30
    smoothing_probability: float = 0.50
    smoothing_sigma: float = 0.8
    probability_noise_probability: float = 0.60
    probability_noise_std: float = 0.08
    morphology_radius: int = 1
    max_holes: int = 2
    max_false_positive_blobs: int = 2
    max_blob_radius: int = 4


@dataclass(frozen=True)
class PropagationSettings:
    """Translation registration safeguards for adjacent slice propagation."""

    upsample_factor: int = 10
    max_translation_pixels: float = 12.0
    minimum_image_std: float = 0.001


@dataclass(frozen=True)
class StreamSimulationSettings:
    """Ordered slice-stream behavior and device preferences."""

    window_size: int = 5
    max_steps_since_full: int = 8
    threshold: float = 0.5
    enable_cuda: bool = True
    enable_mps: bool = True
    deterministic_algorithms: bool = True
    frame_interval_ms: float = 33.333


@dataclass(frozen=True)
class CorruptionScheduleEntry:
    """One fixed slice-index corruption instruction."""

    slice_index: int
    mode: str
    severity: float


@dataclass(frozen=True)
class CorruptionSimulationSettings:
    """Synthetic robustness-corruption settings."""

    enabled: bool = True
    modes: tuple[str, ...] = ("gaussian_noise", "speckle", "dropout", "shadow")
    severities: tuple[float, ...] = (0.15, 0.30, 0.45)
    probability: float = 0.25
    profile: str = "mixed"
    severity_min: float = 0.15
    severity_max: float = 0.45
    combined_min_corruptions: int = 2
    combined_max_corruptions: int = 4
    fixed_schedule: tuple[CorruptionScheduleEntry, ...] = ()


@dataclass(frozen=True)
class QualityAssessmentSettings:
    """Weights and scales for no-reference input-quality estimation."""

    blur_scale: float = 0.015
    noise_scale: float = 0.12
    saturation_tolerance: float = 0.10
    dropout_tolerance: float = 0.20
    temporal_change_scale: float = 0.25
    intensity_std_target: float = 0.12
    percentile_contrast_target: float = 0.60
    gradient_target: float = 0.08
    edge_threshold: float = 0.08
    edge_density_target: float = 0.12
    near_constant_std_threshold: float = 0.008
    near_constant_tolerance: float = 0.35
    missing_line_range_threshold: float = 0.002
    missing_line_mean_threshold: float = 0.02
    missing_line_tolerance: float = 0.08
    dark_pixel_threshold: float = 0.02
    saturated_low_threshold: float = 0.01
    saturated_high_threshold: float = 0.99
    compute_speckle: bool = True
    intensity_weight: float = 0.10
    contrast_weight: float = 0.20
    structure_weight: float = 0.25
    noise_weight: float = 0.15
    integrity_weight: float = 0.30


@dataclass(frozen=True)
class AdaptiveControllerSettings:
    """Thresholds governing full, refine, reuse, and abstain decisions."""

    abstain_quality_threshold: float = 0.25
    full_change_threshold: float = 0.18
    refine_change_threshold: float = 0.07
    full_entropy_threshold: float = 0.42
    refine_entropy_threshold: float = 0.25
    full_disagreement_threshold: float = 0.30
    max_registration_error: float = 0.35


@dataclass(frozen=True)
class EvaluationSettings:
    """Evaluation split, robustness, timing, and output settings."""

    split: str = "test"
    threshold: float = 0.5
    robustness: bool = True
    full_robustness_evaluation: bool = False
    warmup_runs: int = 2
    benchmark_runs: int = 10
    save_predictions: bool = False
    surface_dice_tolerance: float = 2.0
    bootstrap_samples: int = 200
    bootstrap_confidence: float = 0.95
    reliability_bins: int = 10
    risk_coverage_points: int = 20
    robustness_severity_names: tuple[str, ...] = ("mild", "moderate", "severe")
    robustness_severities: tuple[float, ...] = (0.2, 0.5, 0.8)
    max_cases: int | None = None
    threshold_sweep_max_configs: int = 64
    sweep_full_change_thresholds: tuple[float, ...] = (0.14, 0.18, 0.22)
    sweep_refine_change_thresholds: tuple[float, ...] = (0.05, 0.07, 0.10)
    sweep_full_entropy_thresholds: tuple[float, ...] = (0.35, 0.42, 0.50)
    sweep_refine_entropy_thresholds: tuple[float, ...] = (0.20, 0.25, 0.30)
    sweep_max_steps_since_full: tuple[int, ...] = (4, 8, 12)
    sweep_abstain_quality_thresholds: tuple[float, ...] = (0.15, 0.25, 0.35)


@dataclass(frozen=True)
class ApplicationSettings:
    """Interactive application display and upload limits."""

    page_title: str = "EchoStream-3D"
    max_upload_mb: int = 128
    default_case_index: int = 0
    chart_height: int = 300


@dataclass(frozen=True)
class EchoStreamConfig:
    """Complete immutable experiment configuration."""

    seed: int = 42
    paths: ProjectPaths = ProjectPaths()
    data: DatasetSettings = DatasetSettings()
    preprocessing: PreprocessingSettings = PreprocessingSettings()
    augmentation: AugmentationSettings = AugmentationSettings()
    model: SegmentationModelSettings = SegmentationModelSettings()
    training: SegmentationTrainingSettings = SegmentationTrainingSettings()
    refiner: RefinementModelSettings = RefinementModelSettings()
    refiner_training: RefinementTrainingSettings = RefinementTrainingSettings()
    propagation: PropagationSettings = PropagationSettings()
    stream: StreamSimulationSettings = StreamSimulationSettings()
    corruption: CorruptionSimulationSettings = CorruptionSimulationSettings()
    quality: QualityAssessmentSettings = QualityAssessmentSettings()
    controller: AdaptiveControllerSettings = AdaptiveControllerSettings()
    evaluation: EvaluationSettings = EvaluationSettings()
    application: ApplicationSettings = ApplicationSettings()

    def validate(self) -> None:
        """Validate cross-field and range constraints, raising one clear error."""
        errors: list[str] = []
        if self.seed < 0:
            errors.append("seed must be non-negative")
        if self.data.window_size < 1 or self.data.window_size % 2 == 0:
            errors.append("data.window_size must be a positive odd integer")
        if self.stream.window_size < 1 or self.stream.window_size % 2 == 0:
            errors.append("stream.window_size must be a positive odd integer")
        if self.data.window_size != self.stream.window_size:
            errors.append("data.window_size and stream.window_size must match")
        if self.stream.window_size != 5:
            errors.append("stream.window_size must be 5 for the five-slice streaming model")
        if self.data.image_height < 32 or self.data.image_width < 32:
            errors.append("data image dimensions must each be at least 32")
        if self.data.image_height % 4 or self.data.image_width % 4:
            errors.append("data image dimensions must be divisible by 4")
        if self.data.synthetic_cases < 2:
            errors.append("data.synthetic_cases must be at least 2")
        if self.data.slices_per_case is not None and self.data.slices_per_case < 5:
            errors.append("data.slices_per_case must be at least 5 when configured")
        if self.data.synthetic_min_depth < 5:
            errors.append("data.synthetic_min_depth must be at least 5")
        if self.data.synthetic_max_depth < self.data.synthetic_min_depth:
            errors.append("data.synthetic_max_depth cannot be smaller than synthetic_min_depth")
        fractions = (
            self.data.train_fraction,
            self.data.validation_fraction,
            self.data.test_fraction,
        )
        if any(value < 0.0 or value > 1.0 for value in fractions):
            errors.append("data split fractions must be in [0, 1]")
        if abs(sum(fractions) - 1.0) > 1e-6:
            errors.append("data split fractions must sum to 1.0")
        if self.data.split_strategy not in {"patient", "case"}:
            errors.append("data.split_strategy must be 'patient' or 'case'")
        if not 0.0 <= self.data.foreground_sampling_probability <= 1.0:
            errors.append("data.foreground_sampling_probability must be in [0, 1]")
        if self.data.num_workers < 0:
            errors.append("data.num_workers must be non-negative")
        if not 0 <= self.data.case_cache_size <= 8:
            errors.append("data.case_cache_size must be between 0 and 8")
        if self.data.window_padding not in {"edge", "reflect"}:
            errors.append("data.window_padding must be 'edge' or 'reflect'")
        if not 0.0 <= self.model.dropout < 1.0 or self.model.base_channels < 4:
            errors.append("model.dropout must be in [0, 1) and base_channels at least 4")
        if self.model.num_classes < 1:
            errors.append("model.num_classes must be positive")
        expected_class_names = 2 if self.model.num_classes == 1 else self.model.num_classes
        if len(self.model.class_names) != expected_class_names:
            errors.append(
                f"model.class_names must contain {expected_class_names} entries for "
                f"num_classes={self.model.num_classes}"
            )
        if self.model.max_parameters < 1:
            errors.append("model.max_parameters must be positive")
        if not 3 <= self.refiner.depth <= 5:
            errors.append("refiner.depth must be between 3 and 5")
        if self.refiner.channels < 4:
            errors.append("refiner.channels must be at least 4")
        if not 0.0 <= self.refiner.dropout < 1.0:
            errors.append("refiner.dropout must be in [0, 1)")
        if not 1 <= self.refiner.max_parameters <= 250_000:
            errors.append("refiner.max_parameters must be between 1 and 250000")
        for name, settings in (
            ("training", self.training),
            ("refiner_training", self.refiner_training),
        ):
            if settings.batch_size < 1 or settings.epochs < 1:
                errors.append(f"{name}.batch_size and {name}.epochs must be positive")
            if settings.learning_rate <= 0 or settings.weight_decay < 0:
                errors.append(
                    f"{name} learning_rate must be positive and weight_decay non-negative"
                )
            if settings.gradient_clip_norm <= 0:
                errors.append(f"{name}.gradient_clip_norm must be positive")
        if self.training.validation_visualizations < 0:
            errors.append("training.validation_visualizations must be non-negative")
        if self.refiner_training.validation_visualizations < 0:
            errors.append("refiner_training.validation_visualizations must be non-negative")
        perturbation_probabilities = {
            "refiner_training.translation_probability": self.refiner_training.translation_probability,
            "refiner_training.dilation_probability": self.refiner_training.dilation_probability,
            "refiner_training.erosion_probability": self.refiner_training.erosion_probability,
            "refiner_training.boundary_noise_probability": self.refiner_training.boundary_noise_probability,
            "refiner_training.boundary_flip_fraction": self.refiner_training.boundary_flip_fraction,
            "refiner_training.holes_probability": self.refiner_training.holes_probability,
            "refiner_training.removed_components_probability": self.refiner_training.removed_components_probability,
            "refiner_training.false_positive_probability": self.refiner_training.false_positive_probability,
            "refiner_training.smoothing_probability": self.refiner_training.smoothing_probability,
            "refiner_training.probability_noise_probability": self.refiner_training.probability_noise_probability,
        }
        errors.extend(
            f"{name} must be in [0, 1]"
            for name, value in perturbation_probabilities.items()
            if not 0.0 <= value <= 1.0
        )
        if self.refiner_training.max_mask_shift < 0:
            errors.append("refiner_training.max_mask_shift must be non-negative")
        if self.refiner_training.morphology_radius < 0:
            errors.append("refiner_training.morphology_radius must be non-negative")
        if (
            min(
                self.refiner_training.max_holes,
                self.refiner_training.max_false_positive_blobs,
                self.refiner_training.max_blob_radius,
            )
            < 0
        ):
            errors.append("refiner perturbation counts and radii must be non-negative")
        if self.refiner_training.smoothing_sigma < 0:
            errors.append("refiner_training.smoothing_sigma must be non-negative")
        if self.refiner_training.probability_noise_std < 0:
            errors.append("refiner_training.probability_noise_std must be non-negative")
        if self.propagation.upsample_factor < 1:
            errors.append("propagation.upsample_factor must be positive")
        if self.propagation.max_translation_pixels <= 0:
            errors.append("propagation.max_translation_pixels must be positive")
        if self.propagation.minimum_image_std < 0:
            errors.append("propagation.minimum_image_std must be non-negative")
        if (
            not 0
            <= self.preprocessing.lower_percentile
            < self.preprocessing.upper_percentile
            <= 100
        ):
            errors.append("preprocessing percentiles must satisfy 0 <= lower < upper <= 100")
        if self.preprocessing.maximum_depth is not None and self.preprocessing.maximum_depth < 1:
            errors.append("preprocessing.maximum_depth must be positive when configured")
        if self.preprocessing.processed_size_warning_gb <= 0:
            errors.append("preprocessing.processed_size_warning_gb must be positive")
        if self.preprocessing.min_foreground_pixels < 1:
            errors.append("preprocessing.min_foreground_pixels must be positive")
        augmentation_probabilities = {
            "augmentation.horizontal_flip_probability": self.augmentation.horizontal_flip_probability,
            "augmentation.translation_probability": self.augmentation.translation_probability,
            "augmentation.rotation_probability": self.augmentation.rotation_probability,
            "augmentation.gain_probability": self.augmentation.gain_probability,
            "augmentation.gaussian_noise_probability": self.augmentation.gaussian_noise_probability,
            "augmentation.blur_probability": self.augmentation.blur_probability,
        }
        errors.extend(
            f"{name} must be in [0, 1]"
            for name, value in augmentation_probabilities.items()
            if not 0 <= value <= 1
        )
        if self.augmentation.max_translation_pixels < 0:
            errors.append("augmentation.max_translation_pixels must be non-negative")
        if self.augmentation.max_rotation_degrees < 0:
            errors.append("augmentation.max_rotation_degrees must be non-negative")
        if not 0 < self.augmentation.gain_min <= self.augmentation.gain_max:
            errors.append("augmentation gain range must satisfy 0 < gain_min <= gain_max")
        if self.augmentation.gaussian_noise_std < 0 or self.augmentation.blur_sigma < 0:
            errors.append("augmentation noise and blur scales must be non-negative")
        probability_fields = {
            "corruption.probability": self.corruption.probability,
            "controller.abstain_quality_threshold": self.controller.abstain_quality_threshold,
            "controller.full_change_threshold": self.controller.full_change_threshold,
            "controller.refine_change_threshold": self.controller.refine_change_threshold,
            "controller.full_entropy_threshold": self.controller.full_entropy_threshold,
            "controller.refine_entropy_threshold": self.controller.refine_entropy_threshold,
            "controller.full_disagreement_threshold": self.controller.full_disagreement_threshold,
            "controller.max_registration_error": self.controller.max_registration_error,
            "evaluation.threshold": self.evaluation.threshold,
            "stream.threshold": self.stream.threshold,
        }
        errors.extend(
            f"{name} must be in [0, 1]"
            for name, value in probability_fields.items()
            if not 0 <= value <= 1
        )
        if self.stream.frame_interval_ms < 0:
            errors.append("stream.frame_interval_ms must be non-negative")
        if not 0.0 <= self.corruption.severity_min <= self.corruption.severity_max <= 1.0:
            errors.append("corruption severity range must satisfy 0 <= min <= max <= 1")
        if self.corruption.combined_min_corruptions < 1:
            errors.append("corruption.combined_min_corruptions must be positive")
        if self.corruption.combined_max_corruptions < self.corruption.combined_min_corruptions:
            errors.append("corruption combined maximum cannot be smaller than minimum")
        supported_profiles = {"none", "mixed", "noise", "motion", "shadow", "dropout"}
        if self.corruption.profile not in supported_profiles:
            errors.append(
                "corruption.profile must be one of " + ", ".join(sorted(supported_profiles))
            )
        for entry in self.corruption.fixed_schedule:
            if entry.slice_index < 0:
                errors.append("corruption fixed-schedule slice indices must be non-negative")
            if not 0.0 <= entry.severity <= 1.0:
                errors.append("corruption fixed-schedule severities must be in [0, 1]")
        if self.controller.refine_change_threshold > self.controller.full_change_threshold:
            errors.append("controller refine_change_threshold cannot exceed full_change_threshold")
        if self.controller.refine_entropy_threshold > self.controller.full_entropy_threshold:
            errors.append(
                "controller refine_entropy_threshold cannot exceed full_entropy_threshold"
            )
        quality_positive_fields = {
            "quality.blur_scale": self.quality.blur_scale,
            "quality.noise_scale": self.quality.noise_scale,
            "quality.saturation_tolerance": self.quality.saturation_tolerance,
            "quality.dropout_tolerance": self.quality.dropout_tolerance,
            "quality.temporal_change_scale": self.quality.temporal_change_scale,
            "quality.intensity_std_target": self.quality.intensity_std_target,
            "quality.percentile_contrast_target": self.quality.percentile_contrast_target,
            "quality.gradient_target": self.quality.gradient_target,
            "quality.edge_density_target": self.quality.edge_density_target,
            "quality.near_constant_tolerance": self.quality.near_constant_tolerance,
            "quality.missing_line_tolerance": self.quality.missing_line_tolerance,
        }
        errors.extend(
            f"{name} must be positive"
            for name, value in quality_positive_fields.items()
            if value <= 0
        )
        quality_unit_fields = {
            "quality.edge_threshold": self.quality.edge_threshold,
            "quality.near_constant_std_threshold": self.quality.near_constant_std_threshold,
            "quality.missing_line_range_threshold": self.quality.missing_line_range_threshold,
            "quality.missing_line_mean_threshold": self.quality.missing_line_mean_threshold,
            "quality.dark_pixel_threshold": self.quality.dark_pixel_threshold,
            "quality.saturated_low_threshold": self.quality.saturated_low_threshold,
            "quality.saturated_high_threshold": self.quality.saturated_high_threshold,
        }
        errors.extend(
            f"{name} must be in [0, 1]"
            for name, value in quality_unit_fields.items()
            if not 0.0 <= value <= 1.0
        )
        if self.quality.saturated_low_threshold >= self.quality.saturated_high_threshold:
            errors.append("quality saturated thresholds must satisfy low < high")
        quality_weights = (
            self.quality.intensity_weight,
            self.quality.contrast_weight,
            self.quality.structure_weight,
            self.quality.noise_weight,
            self.quality.integrity_weight,
        )
        if any(value < 0 for value in quality_weights) or abs(sum(quality_weights) - 1.0) > 1e-6:
            errors.append("quality score weights must be non-negative and sum to 1.0")
        if self.stream.max_steps_since_full < 1:
            errors.append("stream.max_steps_since_full must be positive")
        if self.evaluation.split not in {"train", "validation", "test"}:
            errors.append("evaluation.split must be train, validation, or test")
        if self.evaluation.warmup_runs < 0 or self.evaluation.benchmark_runs < 1:
            errors.append("evaluation warmup_runs must be non-negative and benchmark_runs positive")
        if self.evaluation.surface_dice_tolerance <= 0:
            errors.append("evaluation.surface_dice_tolerance must be positive")
        if self.evaluation.bootstrap_samples < 1:
            errors.append("evaluation.bootstrap_samples must be positive")
        if not 0.0 < self.evaluation.bootstrap_confidence < 1.0:
            errors.append("evaluation.bootstrap_confidence must be in (0, 1)")
        if self.evaluation.reliability_bins < 2:
            errors.append("evaluation.reliability_bins must be at least 2")
        if self.evaluation.risk_coverage_points < 2:
            errors.append("evaluation.risk_coverage_points must be at least 2")
        if self.evaluation.max_cases is not None and self.evaluation.max_cases < 1:
            errors.append("evaluation.max_cases must be positive when configured")
        if self.evaluation.threshold_sweep_max_configs < 1:
            errors.append("evaluation.threshold_sweep_max_configs must be positive")
        if (
            len(self.evaluation.robustness_severity_names)
            != len(self.evaluation.robustness_severities)
            or not self.evaluation.robustness_severities
        ):
            errors.append(
                "evaluation robustness severity names and values must be non-empty and aligned"
            )
        evaluation_probability_sequences = {
            "evaluation.robustness_severities": self.evaluation.robustness_severities,
            "evaluation.sweep_full_change_thresholds": (
                self.evaluation.sweep_full_change_thresholds
            ),
            "evaluation.sweep_refine_change_thresholds": (
                self.evaluation.sweep_refine_change_thresholds
            ),
            "evaluation.sweep_full_entropy_thresholds": (
                self.evaluation.sweep_full_entropy_thresholds
            ),
            "evaluation.sweep_refine_entropy_thresholds": (
                self.evaluation.sweep_refine_entropy_thresholds
            ),
            "evaluation.sweep_abstain_quality_thresholds": (
                self.evaluation.sweep_abstain_quality_thresholds
            ),
        }
        for name, values in evaluation_probability_sequences.items():
            if not values or any(value < 0.0 or value > 1.0 for value in values):
                errors.append(f"{name} must be a non-empty list with values in [0, 1]")
        if not self.evaluation.sweep_max_steps_since_full or any(
            value < 1 for value in self.evaluation.sweep_max_steps_since_full
        ):
            errors.append("evaluation.sweep_max_steps_since_full must contain positive integers")
        if errors:
            raise ConfigurationError("Invalid configuration:\n- " + "\n- ".join(errors))


T = TypeVar("T")


def _coerce_value(expected: Any, value: Any, location: str) -> Any:
    origin = get_origin(expected)
    args = get_args(expected)
    if origin is tuple:
        if not isinstance(value, (list, tuple)):
            raise ConfigurationError(f"{location} must be a YAML list")
        subtype = args[0] if args else Any
        return tuple(_coerce_value(subtype, item, location) for item in value)
    if origin in (Union, UnionType):
        for subtype in args:
            try:
                return _coerce_value(subtype, value, location)
            except ConfigurationError:
                continue
        raise ConfigurationError(f"{location} has incompatible value {value!r}")
    if hasattr(expected, "__dataclass_fields__"):
        if not isinstance(value, dict):
            raise ConfigurationError(f"{location} must be a YAML mapping")
        return _from_mapping(expected, value, location)
    if expected is Any:
        return value
    if expected is type(None) and value is None:
        return None
    if expected is float and isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if expected is int and isinstance(value, int) and not isinstance(value, bool):
        return value
    if expected is bool and isinstance(value, bool):
        return value
    if expected is str and isinstance(value, str):
        return value
    raise ConfigurationError(
        f"{location} must be {getattr(expected, '__name__', expected)}, got {type(value).__name__}"
    )


def _from_mapping(cls: type[T], values: dict[str, Any], location: str) -> T:
    field_map = {field.name: field for field in fields(cast(Any, cls))}
    unknown = sorted(set(values) - set(field_map))
    if unknown:
        raise ConfigurationError(f"Unknown option(s) at {location}: {', '.join(unknown)}")
    hints = get_type_hints(cls)
    kwargs: dict[str, Any] = {}
    for name, value in values.items():
        kwargs[name] = _coerce_value(hints[name], value, f"{location}.{name}")
    missing = [
        field.name
        for field in field_map.values()
        if field.default is MISSING
        and field.default_factory is MISSING
        and field.name not in kwargs
    ]
    if missing:
        raise ConfigurationError(f"Missing required option(s) at {location}: {', '.join(missing)}")
    return cls(**kwargs)


def load_config(path: str | Path) -> EchoStreamConfig:
    """Load, strictly type-check, validate, and return a YAML configuration."""
    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise ConfigurationError(f"Configuration file does not exist: {config_path}")
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ConfigurationError(f"Invalid YAML in {config_path}: {error}") from error
    if not isinstance(raw, dict):
        raise ConfigurationError("Configuration root must be a YAML mapping")
    config = _from_mapping(EchoStreamConfig, raw, "config")
    root = Path(config.paths.root)
    if not root.is_absolute():
        inferred_root = (
            config_path.parent.parent
            if config_path.parent.name == "configs"
            else config_path.parent
        )
        config = EchoStreamConfig(
            **{
                **config.__dict__,
                "paths": ProjectPaths(
                    **{**config.paths.__dict__, "root": str(inferred_root / root)}
                ),
            }
        )
    config.validate()
    return config
