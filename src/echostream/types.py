"""Shared typed records exchanged across the EchoStream pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float32]
BoolArray = npt.NDArray[np.bool_]


class StreamAction(StrEnum):
    """Controller actions available for an incoming stream frame."""

    FULL = "full"
    REFINE = "refine"
    REUSE = "reuse"
    ABSTAIN = "abstain"


@dataclass(frozen=True)
class CaseRecord:
    """Manifest entry describing one image volume and optional reference mask."""

    case_id: str
    patient_id: str
    image_path: Path
    mask_path: Path | None
    split: str
    slice_axis: int = 2

    @property
    def label_path(self) -> Path | None:
        """Return the segmentation path using manifest-facing terminology."""
        return self.mask_path


@dataclass(frozen=True)
class PreprocessedCaseMetadata:
    """Metadata retained for a preprocessed case array."""

    case_id: str
    patient_id: str
    source_shape: tuple[int, int, int]
    output_shape: tuple[int, int, int]
    source_spacing: tuple[float, float, float]
    affine: FloatArray
    split: str
    output_path: Path


@dataclass(frozen=True)
class StreamFrame:
    """One ordered slice and its 2.5D context window."""

    case_id: str
    index: int
    image: FloatArray
    window: FloatArray
    reference_mask: BoolArray | None = None
    timestamp: float = 0.0
    clean_window: FloatArray | None = field(default=None, repr=False)
    observed_window: FloatArray | None = field(default=None, repr=False)
    clean_center_slice: FloatArray | None = field(default=None, repr=False)
    observed_center_slice: FloatArray | None = field(default=None, repr=False)
    ground_truth: BoolArray | None = field(default=None, repr=False)
    applied_corruptions: tuple[str, ...] = ()
    volume_shape: tuple[int, int, int] | None = None

    @property
    def slice_index(self) -> int:
        """Return the physical volume index of this acquisition frame."""
        return self.index


@dataclass(frozen=True)
class ComponentLatencies:
    """Per-component wall-clock latencies measured with a nanosecond timer."""

    quality_ms: float = 0.0
    propagation_ms: float = 0.0
    controller_ms: float = 0.0
    segmentation_ms: float = 0.0
    refinement_ms: float = 0.0
    uncertainty_ms: float = 0.0
    total_ms: float = 0.0


@dataclass(frozen=True)
class QualityMetrics:
    """No-reference measurements and aggregate quality score for one slice."""

    score: float
    sharpness: float
    noise: float
    saturation: float
    dropout: float
    temporal_change: float
    intensity_std: float = 0.0
    percentile_contrast: float = 0.0
    mean_gradient_magnitude: float = 0.0
    edge_density: float = 0.0
    dark_pixel_fraction: float = 0.0
    saturated_pixel_fraction: float = 0.0
    near_constant_region_fraction: float = 0.0
    difference_from_previous: float = 0.0
    missing_row_fraction: float = 0.0
    missing_column_fraction: float = 0.0
    speckle_estimate: float | None = None


@dataclass(frozen=True)
class UncertaintyMetrics:
    """Predictive uncertainty summaries calculated from a probability mask."""

    mean_entropy: float
    foreground_entropy: float
    confidence: float
    high_entropy_fraction: float = 0.0
    confidence_margin: float = 0.0
    mc_variance: float | None = None
    deterministic_mc_disagreement: float | None = None
    pixelwise_entropy: FloatArray | None = field(default=None, repr=False)

    @property
    def mean_foreground_entropy(self) -> float:
        """Return foreground entropy using the explicit metric name."""
        return self.foreground_entropy

    @property
    def mean_full_image_entropy(self) -> float:
        """Return full-image entropy using the explicit metric name."""
        return self.mean_entropy


@dataclass(frozen=True)
class PropagatedPrediction:
    """Safely propagated probability map and adjacent-slice registration diagnostics."""

    probability: FloatArray
    shift_y: float
    shift_x: float
    registration_error: float
    valid: bool


@dataclass(frozen=True)
class TemporalConsistencyMetrics:
    """Differences between a candidate probability map and its propagated prior."""

    probability_disagreement: float
    binary_mask_disagreement: float
    foreground_area_change: float
    centroid_displacement: float
    boundary_change: float
    sudden_foreground_change: bool
    slices_since_full: int
    aggregate_disagreement: float


@dataclass(frozen=True)
class ThresholdComparison:
    """One auditable numeric threshold comparison made by the controller."""

    value: float
    operator: str
    threshold: float
    triggered: bool


@dataclass(frozen=True)
class ControllerDecision:
    """Adaptive controller action together with its auditable explanation."""

    action: StreamAction
    reason: str
    quality_score: float
    change_score: float
    entropy_score: float
    registration_error: float
    steps_since_full: int
    reason_code: str = ""
    explanation: str = ""
    threshold_comparisons: dict[str, ThresholdComparison] = field(default_factory=dict)
    confidence: float = 0.0
    registration_valid: bool = True
    temporal_disagreement: float = 0.0


@dataclass(frozen=True)
class StreamFrameResult:
    """Output mask, measurements, decision, and latency for one stream frame."""

    frame: StreamFrame
    probability: FloatArray | None
    mask: BoolArray | None
    quality: QualityMetrics
    uncertainty: UncertaintyMetrics | None
    decision: ControllerDecision
    latency_ms: float
    propagation: PropagatedPrediction | None = None
    temporal_consistency: TemporalConsistencyMetrics | None = None
    component_latencies: ComponentLatencies = field(default_factory=ComponentLatencies)
    prediction_valid: bool = False
    dice: float | None = None

    @property
    def latencies(self) -> ComponentLatencies:
        """Return per-component timings using a concise compatibility alias."""
        return self.component_latencies


@dataclass(frozen=True)
class StreamSessionSummary:
    """Aggregate counts, quality, accuracy, and timing for a completed case stream."""

    case_id: str
    frame_count: int
    action_counts: dict[str, int]
    abstention_rate: float
    mean_latency_ms: float
    mean_quality: float
    mean_dice: float | None
    peak_rss_mb: float
    results: tuple[StreamFrameResult, ...] = field(repr=False)
    full_inference_rate: float = 0.0
    reuse_rate: float = 0.0
    refinement_rate: float = 0.0
    median_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    mean_entropy: float | None = None
    valid_frame_dice: float | None = None
    session_id: str | None = None
    output_directory: Path | None = None
