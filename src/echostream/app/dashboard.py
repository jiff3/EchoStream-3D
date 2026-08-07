"""Testable state, validation, exports, and mesh logic for the Streamlit dashboard."""

from __future__ import annotations

import gzip
import io
import json
import pickle
import re
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter_ns
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

from echostream.config import EchoStreamConfig
from echostream.evaluation.statistics import latency_statistics
from echostream.models.inference import (
    PredictionOutput,
    RefinementPredictor,
    SegmentationPredictor,
)
from echostream.reproducibility import select_device
from echostream.streaming.engine import (
    RefinementPredictorProtocol,
    SegmentationPredictorProtocol,
    StreamingInferenceEngine,
)
from echostream.streaming.simulator import VolumeStreamSimulator
from echostream.types import CaseRecord, StreamAction, StreamFrame, StreamFrameResult

MOCK_MODE_LABEL = "DETERMINISTIC MOCK MODE — INTERFACE TESTING ONLY; NOT MODEL RESULTS"
RESEARCH_DISCLAIMER = (
    "EchoStream-3D is for research demonstration only. It is not a medical device, "
    "diagnostic system, or substitute for qualified review."
)

FRAME_COLUMNS = (
    "case_id",
    "slice_index",
    "action",
    "reason_code",
    "reason",
    "quality_score",
    "change_score",
    "entropy",
    "registration_error",
    "prediction_valid",
    "dice",
    "foreground_area_pixels",
    "total_latency_ms",
    "quality_latency_ms",
    "propagation_latency_ms",
    "controller_latency_ms",
    "segmentation_latency_ms",
    "refinement_latency_ms",
    "uncertainty_latency_ms",
    "corruptions_applied",
)


class DashboardValidationError(ValueError):
    """Raised when interface paths, devices, or model inputs are unusable."""


@dataclass(frozen=True)
class DashboardModels:
    """Loaded predictors and explicit provenance for one dashboard session."""

    segmentation: SegmentationPredictorProtocol
    refinement: RefinementPredictorProtocol | None
    device: str
    mock_mode: bool
    segmentation_checkpoint: str | None
    refinement_checkpoint: str | None


@dataclass(frozen=True)
class DashboardMesh:
    """Bounded triangle mesh in display-oriented x, y, z coordinates."""

    vertices_xyz: np.ndarray
    faces: np.ndarray
    downsample_factor: int


@dataclass(frozen=True)
class DashboardExportBundle:
    """Download-ready session artifacts held entirely in memory."""

    frame_csv: bytes
    summary_json: bytes
    predicted_mask_nifti_gz: bytes
    validity_mask_nifti_gz: bytes
    probability_npz: bytes
    report_markdown: bytes


class DeterministicMockPredictor:
    """Produce deterministic pseudo-probabilities solely for interface testing."""

    def __init__(self, threshold: float = 0.5) -> None:
        """Store the mask threshold used by the mock output adapter."""
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be in [0, 1]")
        self.threshold = threshold

    def predict(
        self,
        values: np.ndarray,
        *,
        threshold: float | None = None,
        mc_samples: int = 1,
        seed: int | None = None,
    ) -> PredictionOutput:
        """Return a repeatable image-derived mask clearly marked as mock output."""
        del seed
        if mc_samples != 1:
            raise ValueError("Mock mode supports one deterministic sample")
        selected_threshold = self.threshold if threshold is None else threshold
        if not 0.0 <= selected_threshold <= 1.0:
            raise ValueError("threshold must be in [0, 1]")
        array = np.asarray(values, dtype=np.float32)
        if array.ndim == 4:
            if array.shape[0] != 1:
                raise ValueError("Mock mode expects batch size one")
            array = array[0]
        center = array[array.shape[0] // 2] if array.ndim == 3 else array
        if center.ndim != 2 or not np.isfinite(center).all():
            raise ValueError("Mock input must be one finite image or slice window")
        if np.any(center < 0.0) or np.any(center > 1.0):
            raise ValueError("Mock input must be normalized to [0, 1]")
        start = perf_counter_ns()
        smooth = np.asarray(gaussian_filter(center, sigma=1.0), dtype=np.float32)
        midpoint = float(np.median(smooth))
        scale = max(float(np.std(smooth)), 1e-4)
        logits_2d = np.clip((smooth - midpoint) / scale, -8.0, 8.0)
        probability_2d = 1.0 / (1.0 + np.exp(-logits_2d))
        latency_ms = (perf_counter_ns() - start) / 1_000_000.0
        logits = logits_2d[None, None].astype(np.float32)
        probabilities = probability_2d[None, None].astype(np.float32)
        masks = (probabilities >= selected_threshold).astype(np.uint8)
        return PredictionOutput(
            logits=logits,
            probabilities=probabilities,
            masks=masks,
            latency_ms=latency_ms,
            device="cpu-mock",
            model_type="mock_interface_only",
            mc_samples=1,
        )


def discover_processed_cases(directory: str | Path) -> tuple[CaseRecord, ...]:
    """Discover processed case archives or raise an actionable path error."""
    selected = Path(directory).expanduser().resolve()
    if not selected.exists():
        raise DashboardValidationError(f"Processed-data directory does not exist: {selected}")
    if not selected.is_dir():
        raise DashboardValidationError(f"Processed-data path is not a directory: {selected}")
    paths = sorted(selected.glob("*.npz"))
    if not paths:
        raise DashboardValidationError(
            f"Processed-data directory contains no case .npz files: {selected}"
        )
    return tuple(CaseRecord(path.stem, path.stem, path, None, "", 0) for path in paths)


def validate_dashboard_paths(
    config_path: str | Path,
    processed_directory: str | Path,
    segmentation_checkpoint: str | Path | None,
    refinement_checkpoint: str | Path | None,
    *,
    mock_mode: bool,
) -> tuple[str, ...]:
    """Return all path-validation messages without loading models or volumes."""
    errors: list[str] = []
    config = Path(config_path).expanduser().resolve()
    processed = Path(processed_directory).expanduser().resolve()
    if not config.is_file():
        errors.append(f"Configuration file does not exist: {config}")
    if not processed.exists():
        errors.append(f"Processed-data directory does not exist: {processed}")
    elif not processed.is_dir():
        errors.append(f"Processed-data path is not a directory: {processed}")
    elif not any(processed.glob("*.npz")):
        errors.append(f"Processed-data directory contains no case .npz files: {processed}")
    segmentation_text = (
        "" if segmentation_checkpoint is None else str(segmentation_checkpoint).strip()
    )
    if not mock_mode and not segmentation_text:
        errors.append("A trained segmentation checkpoint is required for real model inference.")
    elif segmentation_text and not Path(segmentation_text).expanduser().resolve().is_file():
        errors.append(
            "Segmentation checkpoint does not exist: "
            f"{Path(segmentation_text).expanduser().resolve()}"
        )
    refinement_text = "" if refinement_checkpoint is None else str(refinement_checkpoint).strip()
    if refinement_text and not Path(refinement_text).expanduser().resolve().is_file():
        errors.append(
            f"Refinement checkpoint does not exist: {Path(refinement_text).expanduser().resolve()}"
        )
    return tuple(errors)


def resolve_dashboard_device(choice: str, config: EchoStreamConfig) -> str:
    """Resolve auto, CPU, CUDA, or MPS selection with availability validation."""
    normalized = choice.lower()
    if normalized == "auto":
        return str(select_device(config.stream.enable_cuda, config.stream.enable_mps))
    if normalized == "cpu":
        return "cpu"
    if normalized == "cuda":
        if not torch.cuda.is_available():
            raise DashboardValidationError("CUDA was selected but is not available.")
        return "cuda"
    if normalized == "mps":
        mps = getattr(torch.backends, "mps", None)
        if mps is None or not mps.is_available():
            raise DashboardValidationError("Apple MPS was selected but is not available.")
        return "mps"
    raise DashboardValidationError(f"Unknown device selection: {choice}")


def load_dashboard_models(
    config: EchoStreamConfig,
    segmentation_checkpoint: str | Path | None,
    refinement_checkpoint: str | Path | None,
    *,
    device_choice: str,
    threshold: float,
    mock_mode: bool,
) -> DashboardModels:
    """Validate and load cached-compatible dashboard predictors."""
    if not 0.0 <= threshold <= 1.0:
        raise DashboardValidationError("Segmentation threshold must be in [0, 1].")
    if mock_mode:
        return DashboardModels(
            segmentation=DeterministicMockPredictor(threshold),
            refinement=None,
            device="cpu-mock",
            mock_mode=True,
            segmentation_checkpoint=None,
            refinement_checkpoint=None,
        )
    if segmentation_checkpoint is None or not str(segmentation_checkpoint).strip():
        raise DashboardValidationError(
            "A trained segmentation checkpoint is required for real model inference."
        )
    segmentation_path = Path(segmentation_checkpoint).expanduser().resolve()
    if not segmentation_path.is_file():
        raise DashboardValidationError(
            f"Segmentation checkpoint does not exist: {segmentation_path}"
        )
    device = resolve_dashboard_device(device_choice, config)
    try:
        segmentation = SegmentationPredictor(
            segmentation_path,
            device=device,
            threshold=threshold,
        )
    except (
        KeyError,
        RuntimeError,
        ValueError,
        OSError,
        EOFError,
        TypeError,
        pickle.UnpicklingError,
    ) as error:
        raise DashboardValidationError(
            f"Could not load segmentation checkpoint {segmentation_path}: {error}"
        ) from error
    if segmentation.model_type != "unet25d":
        raise DashboardValidationError(
            "Streaming research mode requires a unet25d segmentation checkpoint; "
            f"received {segmentation.model_type}."
        )
    refinement: RefinementPredictor | None = None
    refinement_path: Path | None = None
    if refinement_checkpoint is not None and str(refinement_checkpoint).strip():
        refinement_path = Path(refinement_checkpoint).expanduser().resolve()
        if not refinement_path.is_file():
            raise DashboardValidationError(
                f"Refinement checkpoint does not exist: {refinement_path}"
            )
        try:
            refinement = RefinementPredictor(
                refinement_path,
                device=device,
                threshold=threshold,
            )
        except (
            KeyError,
            RuntimeError,
            ValueError,
            OSError,
            EOFError,
            TypeError,
            pickle.UnpicklingError,
        ) as error:
            raise DashboardValidationError(
                f"Could not load refinement checkpoint {refinement_path}: {error}"
            ) from error
    return DashboardModels(
        segmentation=segmentation,
        refinement=refinement,
        device=device,
        mock_mode=False,
        segmentation_checkpoint=str(segmentation_path),
        refinement_checkpoint=None if refinement_path is None else str(refinement_path),
    )


def build_dashboard_frames(
    case: CaseRecord,
    config: EchoStreamConfig,
    *,
    direction: str,
    corruption_profile: str,
    corruption_severity: float,
    seed: int,
    start_slice: int,
    end_slice: int,
) -> tuple[StreamFrame, ...]:
    """Build a bounded deterministic acquisition sequence for the interface."""
    if start_slice < 0 or end_slice < start_slice:
        raise DashboardValidationError("Slice bounds must satisfy 0 <= start <= end.")
    if not 0.0 <= corruption_severity <= 1.0:
        raise DashboardValidationError("Corruption severity must be in [0, 1].")
    clean = corruption_profile == "none" or corruption_severity == 0.0
    settings = replace(
        config.corruption,
        enabled=not clean,
        profile="none" if clean else corruption_profile,
        probability=0.0 if clean else 1.0,
        severity_min=corruption_severity,
        severity_max=corruption_severity,
        fixed_schedule=(),
    )
    try:
        all_frames = tuple(
            VolumeStreamSimulator(
                case,
                config,
                direction=direction,
                corruption_settings=settings,
                seed=seed,
            )
        )
    except (FileNotFoundError, OSError, ValueError) as error:
        raise DashboardValidationError(
            f"Could not create stream for case {case.case_id}: {error}"
        ) from error
    depth = all_frames[0].volume_shape[0] if all_frames and all_frames[0].volume_shape else 0
    if end_slice >= depth:
        raise DashboardValidationError(f"End slice {end_slice} is outside case depth {depth}.")
    selected = tuple(frame for frame in all_frames if start_slice <= frame.index <= end_slice)
    if not selected:
        raise DashboardValidationError("Selected slice interval contains no stream frames.")
    return selected


class DashboardSession:
    """Own finite playback position and production-engine state for one case."""

    def __init__(
        self,
        config: EchoStreamConfig,
        frames: tuple[StreamFrame, ...],
        models: DashboardModels,
        *,
        stream_metadata: dict[str, Any] | None = None,
    ) -> None:
        """Create an engine and initialize an empty, bounded playback session."""
        if not frames:
            raise ValueError("DashboardSession requires at least one frame")
        self.config = config
        self.frames = frames
        self.models = models
        self.stream_metadata = {} if stream_metadata is None else dict(stream_metadata)
        self.engine = StreamingInferenceEngine(
            models.segmentation,
            config,
            models.refinement,
        )
        self.view_position = -1
        self.restart()

    @property
    def results(self) -> tuple[StreamFrameResult, ...]:
        """Return all processed results in acquisition order."""
        return tuple(self.engine.results)

    @property
    def current_result(self) -> StreamFrameResult | None:
        """Return the currently viewed processed result, when available."""
        if self.view_position < 0 or self.view_position >= len(self.engine.results):
            return None
        return self.engine.results[self.view_position]

    @property
    def has_remaining(self) -> bool:
        """Return whether at least one acquisition frame remains unprocessed."""
        return len(self.engine.results) < len(self.frames)

    @property
    def processed_count(self) -> int:
        """Return the number of frames processed by the engine."""
        return len(self.engine.results)

    def restart(self) -> None:
        """Clear engine history, reconstructed volumes, and playback position."""
        shape = self.frames[0].volume_shape
        if shape is None:
            center = self.frames[0].image
            shape = (max(frame.index for frame in self.frames) + 1, *center.shape)
        self.engine.reset(self.frames[0].case_id, shape)
        self.view_position = -1

    def previous(self) -> StreamFrameResult | None:
        """Move to the preceding processed result without changing engine state."""
        if self.view_position > 0:
            self.view_position -= 1
        return self.current_result

    def process_next(self, *, force_full: bool = False) -> StreamFrameResult | None:
        """Advance history or process exactly one new finite stream frame."""
        if self.view_position + 1 < len(self.engine.results):
            self.view_position += 1
            return self.current_result
        if not self.has_remaining:
            return self.current_result
        position = len(self.engine.results)
        result = self.engine.process_frame(self.frames[position], force_full=force_full)
        self.view_position = len(self.engine.results) - 1
        return result

    def force_full_next(self) -> StreamFrameResult | None:
        """Process the next unprocessed frame using explicit full inference."""
        if not self.has_remaining:
            return self.current_result
        self.view_position = len(self.engine.results) - 1
        return self.process_next(force_full=True)

    def jump_to_slice(self, slice_index: int) -> StreamFrameResult:
        """Process sequentially as needed, then view one selected physical slice."""
        positions = [index for index, frame in enumerate(self.frames) if frame.index == slice_index]
        if not positions:
            raise DashboardValidationError(
                f"Slice {slice_index} is outside the configured stream interval."
            )
        target_position = positions[0]
        while len(self.engine.results) <= target_position:
            self.view_position = len(self.engine.results) - 1
            result = self.process_next()
            if result is None:
                raise RuntimeError("Stream ended before the requested slice was processed")
        self.view_position = target_position
        selected = self.current_result
        assert selected is not None
        return selected

    def process_remaining(self) -> tuple[StreamFrameResult, ...]:
        """Process every remaining frame once and stop at the finite stream end."""
        while self.has_remaining:
            self.view_position = len(self.engine.results) - 1
            self.process_next()
        self.view_position = len(self.engine.results) - 1
        return self.results

    def reconstructed_volumes(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return probability, predicted-mask, and validity volumes without copying."""
        probability = self.engine.probability_volume
        mask = self.engine.predicted_mask_volume
        validity = self.engine.prediction_validity_volume
        if probability is None or mask is None or validity is None:
            raise RuntimeError("Dashboard engine volumes are not initialized")
        return probability, mask, validity


def frame_results_table(results: tuple[StreamFrameResult, ...]) -> pd.DataFrame:
    """Convert processed frame results into the stable export schema."""
    rows: list[dict[str, Any]] = []
    for result in results:
        latency = result.component_latencies
        registration_error = float(result.decision.registration_error)
        if not np.isfinite(registration_error):
            registration_error = 1.0
        rows.append(
            {
                "case_id": result.frame.case_id,
                "slice_index": result.frame.index,
                "action": result.decision.action.value,
                "reason_code": result.decision.reason_code,
                "reason": result.decision.explanation or result.decision.reason,
                "quality_score": result.quality.score,
                "change_score": result.decision.change_score,
                "entropy": 0.0 if result.uncertainty is None else result.uncertainty.mean_entropy,
                "registration_error": registration_error,
                "prediction_valid": result.prediction_valid,
                "dice": 0.0 if result.dice is None else result.dice,
                "foreground_area_pixels": 0 if result.mask is None else int(result.mask.sum()),
                "total_latency_ms": latency.total_ms,
                "quality_latency_ms": latency.quality_ms,
                "propagation_latency_ms": latency.propagation_ms,
                "controller_latency_ms": latency.controller_ms,
                "segmentation_latency_ms": latency.segmentation_ms,
                "refinement_latency_ms": latency.refinement_ms,
                "uncertainty_latency_ms": latency.uncertainty_ms,
                "corruptions_applied": ";".join(result.frame.applied_corruptions) or "none",
            }
        )
    return pd.DataFrame(rows, columns=FRAME_COLUMNS)


def dashboard_summary(session: DashboardSession) -> dict[str, Any]:
    """Return finite aggregate metrics and action distributions for current results."""
    table = frame_results_table(session.results)
    counts = Counter(table["action"]) if not table.empty else Counter()
    count = len(table)
    latency = latency_statistics(
        [] if table.empty else table["total_latency_ms"].to_numpy(dtype=np.float64)
    )
    valid_dice = (
        table.loc[table["prediction_valid"], "dice"].to_numpy(dtype=np.float64)
        if not table.empty
        else np.asarray([], dtype=np.float64)
    )
    entropies = (
        table.loc[table["prediction_valid"], "entropy"].to_numpy(dtype=np.float64)
        if not table.empty
        else np.asarray([], dtype=np.float64)
    )
    return {
        "case_id": session.frames[0].case_id,
        "processed_frames": count,
        "configured_frames": len(session.frames),
        "action_counts": {action.value: counts[action.value] for action in StreamAction},
        "abstention_rate": counts[StreamAction.ABSTAIN.value] / max(count, 1),
        "full_inference_rate": counts[StreamAction.FULL.value] / max(count, 1),
        "refinement_rate": counts[StreamAction.REFINE.value] / max(count, 1),
        "reuse_rate": counts[StreamAction.REUSE.value] / max(count, 1),
        "mean_quality": float(table["quality_score"].mean()) if count else 0.0,
        "mean_entropy": float(np.mean(entropies)) if entropies.size else 0.0,
        "valid_frame_dice": float(np.mean(valid_dice)) if valid_dice.size else 0.0,
        "valid_prediction_rate": (float(table["prediction_valid"].mean()) if count else 0.0),
        **latency,
        "mock_mode": session.models.mock_mode,
    }


def serialize_nifti_gz(
    values: np.ndarray,
    affine: np.ndarray | None = None,
) -> bytes:
    """Serialize a three-dimensional array as gzip-compressed NIfTI bytes."""
    array = np.asarray(values)
    if array.ndim != 3:
        raise ValueError("NIfTI export requires a three-dimensional array")
    selected_affine = np.eye(4, dtype=np.float32) if affine is None else np.asarray(affine)
    if selected_affine.shape != (4, 4) or not np.isfinite(selected_affine).all():
        raise ValueError("NIfTI affine must be a finite 4x4 matrix")
    image = nib.Nifti1Image(array, selected_affine)
    return gzip.compress(image.to_bytes(), compresslevel=6)


def load_case_affine(path: str | Path) -> np.ndarray:
    """Load a stored processed-case affine, falling back to identity safely."""
    try:
        with np.load(Path(path), allow_pickle=False) as archive:
            if "affine" in archive.files:
                affine = np.asarray(archive["affine"], dtype=np.float32)
                if affine.shape == (4, 4) and np.isfinite(affine).all():
                    return affine
    except (OSError, ValueError, KeyError):
        return np.eye(4, dtype=np.float32)
    return np.eye(4, dtype=np.float32)


def is_synthetic_demo_case(path: str | Path) -> bool:
    """Detect the repository generator's default processed-case provenance."""
    selected = Path(path)
    try:
        with np.load(selected, allow_pickle=False) as archive:
            if "metadata" not in archive.files:
                return False
            metadata = json.loads(str(archive["metadata"].item()))
        source = str(metadata.get("fingerprint", {}).get("image_path", ""))
        case_id = str(metadata.get("case_id", selected.stem))
        normalized_source = source.replace("\\", "/").lower()
        return bool(
            re.fullmatch(r"case_\d{4}", case_id)
            and "/data/raw/" in normalized_source
            and normalized_source.endswith(("/image.nii.gz", "/image.npz"))
        )
    except (OSError, ValueError, TypeError, KeyError):
        return False


def _npz_bytes(probability: np.ndarray, validity: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.savez_compressed(
        buffer,
        probability=probability.astype(np.float32, copy=False),
        validity=validity.astype(np.uint8, copy=False),
    )
    return buffer.getvalue()


def _quality_warnings(session: DashboardSession) -> list[str]:
    warnings: list[str] = []
    for result in session.results:
        if result.decision.action is StreamAction.ABSTAIN:
            warnings.append(
                f"Slice {result.frame.index}: prediction withheld ({result.decision.reason_code})."
            )
        elif result.quality.score < session.config.controller.abstain_quality_threshold + 0.05:
            warnings.append(
                f"Slice {result.frame.index}: quality near abstention threshold "
                f"({result.quality.score:.3f})."
            )
    return warnings


def build_dashboard_exports(
    session: DashboardSession,
    *,
    affine: np.ndarray | None = None,
) -> DashboardExportBundle:
    """Build all required downloads from current in-memory session state."""
    probability, mask, validity = session.reconstructed_volumes()
    table = frame_results_table(session.results)
    summary = dashboard_summary(session)
    summary["configuration"] = asdict(session.config)
    summary["model"] = {
        "segmentation_checkpoint": session.models.segmentation_checkpoint,
        "refinement_checkpoint": session.models.refinement_checkpoint,
        "device": session.models.device,
        "mock_mode": session.models.mock_mode,
        "mock_label": MOCK_MODE_LABEL if session.models.mock_mode else None,
    }
    summary["stream_settings"] = {
        "first_slice": session.frames[0].index,
        "last_slice": session.frames[-1].index,
        "acquisition_order": [frame.index for frame in session.frames],
        "segmentation_threshold": session.config.stream.threshold,
        **session.stream_metadata,
    }
    summary["quality_warnings"] = _quality_warnings(session)
    summary["disclaimer"] = RESEARCH_DISCLAIMER
    json_bytes = json.dumps(
        summary,
        indent=2,
        sort_keys=True,
        default=str,
        allow_nan=False,
    ).encode("utf-8")
    warnings = summary["quality_warnings"]
    warning_lines = (
        "\n".join(f"- {warning}" for warning in warnings)
        if warnings
        else "- No abstentions or near-threshold quality warnings in processed frames."
    )
    model_description = (
        MOCK_MODE_LABEL
        if session.models.mock_mode
        else f"Segmentation: `{session.models.segmentation_checkpoint}`\n\n"
        f"Refiner: `{session.models.refinement_checkpoint or 'disabled'}`"
    )
    report = f"""# EchoStream-3D Research Session Report

> {RESEARCH_DISCLAIMER}

## Provenance

- Case ID: `{summary["case_id"]}`
- Device: `{session.models.device}`
- Model mode: {model_description}
- Processed frames: {summary["processed_frames"]} / {summary["configured_frames"]}

## Stream settings

```json
{json.dumps(summary["stream_settings"], indent=2, sort_keys=True)}
```

## Aggregate metrics

```json
{json.dumps({key: value for key, value in summary.items() if key not in {"configuration", "model", "stream_settings", "quality_warnings", "disclaimer"}}, indent=2, sort_keys=True)}
```

## Action distribution

```json
{json.dumps(summary["action_counts"], indent=2, sort_keys=True)}
```

## Checkpoint information

```json
{json.dumps(summary["model"], indent=2, sort_keys=True)}
```

## Quality warnings

{warning_lines}

## Configuration

```json
{json.dumps(summary["configuration"], indent=2, sort_keys=True, default=str)}
```
"""
    return DashboardExportBundle(
        frame_csv=table.to_csv(index=False).encode("utf-8"),
        summary_json=json_bytes,
        predicted_mask_nifti_gz=serialize_nifti_gz(mask.astype(np.uint8), affine),
        validity_mask_nifti_gz=serialize_nifti_gz(validity.astype(np.uint8), affine),
        probability_npz=_npz_bytes(probability, validity),
        report_markdown=report.encode("utf-8"),
    )


def prepare_mask_mesh(
    mask: np.ndarray,
    validity: np.ndarray,
    *,
    max_voxels: int = 128**3,
    max_faces: int = 50_000,
) -> DashboardMesh | None:
    """Create a bounded mesh from valid processed slices or return None when empty."""
    values = np.asarray(mask, dtype=bool)
    valid = np.asarray(validity, dtype=bool)
    if values.ndim != 3:
        raise ValueError("Mask mesh input must be three-dimensional")
    if valid.shape == (values.shape[0],):
        valid = np.broadcast_to(valid[:, None, None], values.shape)
    if valid.shape != values.shape:
        raise ValueError("Validity must match mask shape or contain one value per slice")
    if max_voxels < 8 or max_faces < 1:
        raise ValueError("Mesh limits must be positive and max_voxels at least 8")
    selected = np.logical_and(values, valid)
    if not np.any(selected):
        return None
    factor = max(1, int(np.ceil((selected.size / max_voxels) ** (1.0 / 3.0))))
    if factor == 1:
        downsampled = selected
    else:
        padding = tuple((0, (-size) % factor) for size in selected.shape)
        pooled_source = np.pad(selected, padding, mode="constant")
        pooled_shape = tuple(size // factor for size in pooled_source.shape)
        downsampled = pooled_source.reshape(
            pooled_shape[0],
            factor,
            pooled_shape[1],
            factor,
            pooled_shape[2],
            factor,
        ).max(axis=(1, 3, 5))
    padded = np.pad(downsampled.astype(np.uint8), 1, mode="constant")
    vertices, faces, _, _ = marching_cubes(padded, level=0.5)
    vertices = (vertices - 1.0) * factor
    vertices_xyz = vertices[:, [2, 1, 0]].astype(np.float32)
    selected_faces = faces.astype(np.int32)
    if selected_faces.shape[0] > max_faces:
        stride = int(np.ceil(selected_faces.shape[0] / max_faces))
        selected_faces = selected_faces[::stride][:max_faces]
    return DashboardMesh(vertices_xyz, selected_faces, factor)
