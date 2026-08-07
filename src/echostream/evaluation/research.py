"""End-to-end four-system evaluation, robustness, and threshold-sweep orchestration."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from echostream.config import (
    CorruptionScheduleEntry,
    EchoStreamConfig,
)
from echostream.data.dataset import load_processed_case
from echostream.data.manifest import load_manifest, split_records
from echostream.evaluation.figures import create_evaluation_figures
from echostream.evaluation.metrics import (
    average_symmetric_surface_distance,
    hausdorff_distance_95,
    segmentation_metrics,
    surface_dice_score,
)
from echostream.evaluation.pareto import identify_pareto_front
from echostream.evaluation.reliability import (
    brier_score,
    calibration_bins,
    entropy_error_correlation,
    expected_calibration_error,
    negative_log_likelihood,
    risk_coverage_curve,
)
from echostream.evaluation.statistics import latency_statistics, summary_statistics
from echostream.evaluation.systems import (
    SYSTEM_NAMES,
    SystemCaseOutput,
    run_independent_system,
    run_streaming_system,
    warm_up_predictors,
)
from echostream.evaluation.temporal import temporal_metrics
from echostream.evaluation.thresholds import (
    cache_threshold_candidates,
    generate_sweep_configurations,
    replay_threshold_configuration,
)
from echostream.models.inference import RefinementPredictor, SegmentationPredictor
from echostream.streaming.simulator import VolumeStreamSimulator
from echostream.types import CaseRecord, StreamFrame

ROBUSTNESS_CATEGORIES = (
    "speckle",
    "blur",
    "gain_shift",
    "translation",
    "acoustic_shadow",
    "partial_dropout",
    "entire_slice_dropout",
    "mixed",
)

SEGMENTATION_METRICS = (
    "dice",
    "iou",
    "precision",
    "recall",
    "specificity",
    "accuracy",
    "pixel_accuracy",
    "foreground_area_error",
    "hausdorff_95",
    "average_symmetric_surface_distance",
    "surface_dice",
)


@dataclass(frozen=True)
class EvaluationArtifacts:
    """Paths produced by one completed research evaluation."""

    output_directory: Path
    per_frame: Path
    per_case: Path
    aggregate_metrics: Path
    robustness_metrics: Path
    threshold_sweep: Path
    pareto_front: Path
    summary: Path
    figures: tuple[Path, ...]


@dataclass(frozen=True)
class EvaluationRunner:
    """Own one reproducible four-system evaluation and its output destination."""

    config: EchoStreamConfig
    segmentation_checkpoint: str | Path
    baseline_checkpoint: str | Path
    refiner_checkpoint: str | Path
    name: str
    device: str | None = None

    def run(self) -> EvaluationArtifacts:
        """Validate inputs, evaluate all configured conditions, and save artifacts."""
        return run_research_evaluation(
            self.config,
            self.segmentation_checkpoint,
            self.baseline_checkpoint,
            self.refiner_checkpoint,
            name=self.name,
            device=self.device,
        )


def _resolved_checkpoint(path: str | Path, description: str) -> Path:
    selected = Path(path).expanduser().resolve()
    if not selected.is_file():
        raise FileNotFoundError(f"{description} checkpoint does not exist: {selected}")
    return selected


def _evaluation_records(config: EchoStreamConfig) -> list[CaseRecord]:
    manifest = (
        config.paths.resolve(config.paths.manifests) / f"processed_{config.data.manifest_name}"
    )
    records = split_records(load_manifest(manifest), config.evaluation.split)
    if not records:
        raise ValueError(f"No cases found in evaluation split {config.evaluation.split!r}")
    selected = records[: config.evaluation.max_cases]
    for record in selected:
        if not record.image_path.is_file():
            raise FileNotFoundError(
                f"Case {record.case_id}: processed case does not exist: {record.image_path}"
            )
    return selected


def _scheduled_mode(category: str, index: int) -> str:
    choices = {
        "speckle": ("speckle",),
        "blur": ("gaussian_blur",),
        "gain_shift": ("gain",),
        "translation": ("horizontal_translation", "vertical_translation"),
        "acoustic_shadow": ("rectangular_shadow", "wedge_shadow"),
        "partial_dropout": (
            "pixel_dropout",
            "missing_horizontal_bands",
            "missing_vertical_bands",
        ),
    }
    return choices[category][index % len(choices[category])]


def make_evaluation_frames(
    record: CaseRecord,
    config: EchoStreamConfig,
    *,
    corruption: str = "clean",
    severity: float = 0.0,
) -> tuple[StreamFrame, ...]:
    """Create a deterministic clean or category-specific corrupted case stream."""
    if corruption == "clean":
        settings = replace(config.corruption, enabled=False, profile="none", fixed_schedule=())
        return tuple(
            VolumeStreamSimulator(
                record,
                config,
                corruption_settings=settings,
                seed=config.seed,
            )
        )
    if corruption not in ROBUSTNESS_CATEGORIES:
        raise ValueError(f"Unknown robustness category: {corruption}")
    depth = load_processed_case(record.image_path, mmap=True)[0].shape[0]
    if corruption == "mixed":
        settings = replace(
            config.corruption,
            enabled=True,
            profile="mixed",
            probability=1.0,
            severity_min=severity,
            severity_max=severity,
            fixed_schedule=(),
        )
    elif corruption == "entire_slice_dropout":
        count = max(1, int(np.ceil(depth * (0.05 + 0.25 * severity))))
        indices = np.linspace(1, max(depth - 2, 1), count, dtype=int)
        schedule = tuple(
            CorruptionScheduleEntry(int(index), "slice_dropout", severity)
            for index in np.unique(indices)
        )
        settings = replace(
            config.corruption,
            enabled=True,
            profile="dropout",
            probability=0.0,
            fixed_schedule=schedule,
        )
    else:
        schedule = tuple(
            CorruptionScheduleEntry(index, _scheduled_mode(corruption, index), severity)
            for index in range(depth)
        )
        settings = replace(
            config.corruption,
            enabled=True,
            profile="mixed",
            probability=0.0,
            fixed_schedule=schedule,
        )
    return tuple(
        VolumeStreamSimulator(
            record,
            config,
            corruption_settings=settings,
            seed=config.seed,
        )
    )


def _case_metrics(
    output: SystemCaseOutput,
    target: np.ndarray,
    config: EchoStreamConfig,
) -> dict[str, float]:
    valid = output.validity
    coverage = float(np.mean(valid)) if valid.size else 0.0
    if np.any(valid):
        probability = output.probability[valid]
        expected = target[valid]
        result = segmentation_metrics(
            probability,
            expected,
            threshold=config.evaluation.threshold,
        )
        result["pixel_accuracy"] = result["accuracy"]
        result["hausdorff_95"] = hausdorff_distance_95(
            probability,
            expected,
            threshold=config.evaluation.threshold,
        )
        result["average_symmetric_surface_distance"] = average_symmetric_surface_distance(
            probability,
            expected,
            threshold=config.evaluation.threshold,
        )
        result["surface_dice"] = surface_dice_score(
            probability,
            expected,
            threshold=config.evaluation.threshold,
            tolerance=config.evaluation.surface_dice_tolerance,
        )
    else:
        result = {name: 0.0 for name in SEGMENTATION_METRICS}
    result["coverage"] = coverage
    result["effective_dice"] = result["dice"] * coverage
    result.update(
        temporal_metrics(
            output.probability,
            output.mask,
            output.validity,
            ground_truth=target,
        )
    )
    result["expected_calibration_error"] = expected_calibration_error(
        output.probability,
        target,
        bins=config.evaluation.reliability_bins,
        validity=output.validity,
    )
    result["brier_score"] = brier_score(
        output.probability,
        target,
        validity=output.validity,
    )
    result["negative_log_likelihood"] = negative_log_likelihood(
        output.probability,
        target,
        validity=output.validity,
    )
    result["entropy_error_correlation"] = entropy_error_correlation(
        output.probability,
        target,
        validity=output.validity,
    )
    curve = risk_coverage_curve(
        output.probability,
        target,
        validity=output.validity,
        points=config.evaluation.risk_coverage_points,
    )
    result["area_under_risk_coverage_curve"] = curve.aurc
    result["selective_dice_at_max_coverage"] = (
        float(curve.selective_dice[-1]) if curve.selective_dice.size else 0.0
    )
    latencies = [float(row["total_latency_ms"]) for row in output.frame_rows]
    result.update(latency_statistics(latencies))
    counts = Counter(str(row["action"]) for row in output.frame_rows)
    frame_count = max(len(output.frame_rows), 1)
    for action in ("full", "refine", "reuse", "abstain"):
        result[f"{action}_rate"] = counts[action] / frame_count
    result["full_inference_rate"] = result["full_rate"]
    result["refinement_rate"] = result["refine_rate"]
    result["abstention_rate"] = result["abstain_rate"]
    result["full_inferences_avoided"] = 1.0 - result["full_rate"]
    result["peak_memory_mb"] = output.peak_memory_mb
    return {key: float(value) for key, value in result.items()}


def _annotate_frame_rows(
    output: SystemCaseOutput,
    target: np.ndarray,
    case_id: str,
    corruption: str,
    severity_name: str,
    severity: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in output.frame_rows:
        index = int(row["slice_index"])
        valid = bool(row["prediction_valid"])
        metrics = (
            segmentation_metrics(output.probability[index], target[index])
            if valid
            else {
                name: 0.0
                for name in (
                    "dice",
                    "iou",
                    "precision",
                    "recall",
                    "specificity",
                    "accuracy",
                    "foreground_area_error",
                )
            }
        )
        metrics["pixel_accuracy"] = metrics["accuracy"]
        rows.append(
            {
                "system": output.system,
                "case_id": case_id,
                "corruption": corruption,
                "severity_name": severity_name,
                "severity": severity,
                **row,
                **metrics,
                "segmentation_error": 1.0 - float(metrics["dice"]),
            }
        )
    return rows


def _system_resources(
    system: str,
    baseline: SegmentationPredictor,
    segmentation: SegmentationPredictor,
    refiner: RefinementPredictor,
) -> tuple[int, int]:
    if system == "2d_independent":
        return (
            sum(parameter.numel() for parameter in baseline.model.parameters()),
            baseline.checkpoint_path.stat().st_size,
        )
    segmentation_parameters = sum(
        parameter.numel() for parameter in segmentation.model.parameters()
    )
    segmentation_size = segmentation.checkpoint_path.stat().st_size
    if system == "echostream_adaptive":
        return (
            segmentation_parameters
            + sum(parameter.numel() for parameter in refiner.model.parameters()),
            segmentation_size + refiner.checkpoint_path.stat().st_size,
        )
    return segmentation_parameters, segmentation_size


def _aggregate_cases(per_case: pd.DataFrame, config: EchoStreamConfig) -> pd.DataFrame:
    metric_names = [
        *SEGMENTATION_METRICS,
        "coverage",
        "effective_dice",
        "consecutive_probability_difference",
        "consecutive_binary_difference",
        "foreground_volume_variation",
        "centroid_displacement",
        "mask_flicker_score",
        "invalid_frame_rate",
        "sudden_foreground_change_count",
        "ground_truth_conditioned_consistency",
        "expected_calibration_error",
        "brier_score",
        "negative_log_likelihood",
        "entropy_error_correlation",
        "area_under_risk_coverage_curve",
        "selective_dice_at_max_coverage",
    ]
    rows: list[dict[str, Any]] = []
    grouped = per_case.groupby(
        ["system", "corruption", "severity_name", "severity"], sort=False, dropna=False
    )
    for keys, group in grouped:
        system, corruption, severity_name, severity = keys
        row: dict[str, Any] = {
            "system": system,
            "corruption": corruption,
            "severity_name": severity_name,
            "severity": float(str(severity)),
            "case_count": len(group),
            "model_parameter_count": int(group["model_parameter_count"].iloc[0]),
            "checkpoint_size_bytes": int(group["checkpoint_size_bytes"].iloc[0]),
        }
        for metric in metric_names:
            statistics = summary_statistics(
                group[metric].to_numpy(dtype=np.float64),
                bootstrap_samples=config.evaluation.bootstrap_samples,
                confidence=config.evaluation.bootstrap_confidence,
                seed=config.seed,
            )
            for name, value in statistics.items():
                row[f"{metric}_{name}"] = value
        frame_latencies = np.concatenate(
            [np.asarray(values, dtype=np.float64) for values in group["latency_values"]]
        )
        row.update(latency_statistics(frame_latencies))
        for action in ("full", "refine", "reuse", "abstain"):
            row[f"{action}_rate"] = float(group[f"{action}_rate"].mean())
        row["full_inference_rate"] = row["full_rate"]
        row["refinement_rate"] = row["refine_rate"]
        row["reuse_rate"] = row["reuse_rate"]
        row["abstention_rate"] = row["abstain_rate"]
        row["full_inferences_avoided"] = 1.0 - row["full_rate"]
        row["peak_memory_mb"] = float(group["peak_memory_mb"].max())
        rows.append(row)
    aggregate = pd.DataFrame(rows)
    reference = {
        (row.corruption, row.severity_name): row.effective_dice_mean
        for row in aggregate[aggregate["system"] == "25d_always_full"].itertuples()
    }
    retained: list[float] = []
    for aggregate_row in aggregate.itertuples():
        denominator = float(
            str(reference.get((aggregate_row.corruption, aggregate_row.severity_name), 0.0))
        )
        effective_dice = float(str(aggregate_row.effective_dice_mean))
        retained.append(100.0 * effective_dice / denominator if denominator > 0 else 0.0)
    aggregate["accuracy_retained_percent"] = retained
    return aggregate


def _robustness_table(aggregate: pd.DataFrame) -> pd.DataFrame:
    clean = {
        row.system: row.dice_mean
        for row in aggregate[aggregate["corruption"] == "clean"].itertuples()
    }
    rows: list[dict[str, Any]] = []
    for aggregate_row in aggregate[aggregate["corruption"] != "clean"].itertuples():
        clean_dice = float(str(clean.get(aggregate_row.system, 0.0)))
        degradation = clean_dice - float(str(aggregate_row.dice_mean))
        rows.append(
            {
                "system": aggregate_row.system,
                "corruption": aggregate_row.corruption,
                "severity_name": aggregate_row.severity_name,
                "severity": aggregate_row.severity,
                "mean_dice": aggregate_row.dice_mean,
                "clean_mean_dice": clean_dice,
                "absolute_degradation": degradation,
                "relative_degradation": degradation / clean_dice if clean_dice > 0 else 0.0,
                "p95_latency_ms": aggregate_row.p95_latency_ms,
                "invalid_frame_rate": aggregate_row.invalid_frame_rate_mean,
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "system",
            "corruption",
            "severity_name",
            "severity",
            "mean_dice",
            "clean_mean_dice",
            "absolute_degradation",
            "relative_degradation",
            "p95_latency_ms",
            "invalid_frame_rate",
        ],
    )


def aggregate_case_metrics(per_case: pd.DataFrame, config: EchoStreamConfig) -> pd.DataFrame:
    """Aggregate case rows with descriptive and bootstrap statistics."""
    return _aggregate_cases(per_case, config)


def build_robustness_table(aggregate: pd.DataFrame) -> pd.DataFrame:
    """Calculate corruption degradation relative to each system's clean Dice."""
    return _robustness_table(aggregate)


def _assert_finite_table(frame: pd.DataFrame, name: str) -> None:
    numeric = frame.select_dtypes(include=[np.number])
    if not numeric.empty and not np.isfinite(numeric.to_numpy(dtype=np.float64)).all():
        raise ValueError(f"{name} contains nonfinite numeric values")


def run_research_evaluation(
    config: EchoStreamConfig,
    segmentation_checkpoint: str | Path,
    baseline_checkpoint: str | Path,
    refiner_checkpoint: str | Path,
    *,
    name: str,
    device: str | None = None,
) -> EvaluationArtifacts:
    """Evaluate all systems, robustness conditions, and cached controller settings."""
    if not name.strip() or Path(name).name != name:
        raise ValueError("Evaluation name must be a non-empty directory-safe name")
    segmentation_path = _resolved_checkpoint(segmentation_checkpoint, "2.5D segmentation")
    baseline_path = _resolved_checkpoint(baseline_checkpoint, "2D baseline")
    refiner_path = _resolved_checkpoint(refiner_checkpoint, "Refiner")
    records = _evaluation_records(config)
    output_directory = config.paths.resolve("artifacts") / "evaluations" / name
    if output_directory.exists():
        raise FileExistsError(f"Evaluation output already exists: {output_directory}")

    baseline = SegmentationPredictor(
        baseline_path, device=device, threshold=config.evaluation.threshold
    )
    segmentation = SegmentationPredictor(
        segmentation_path, device=device, threshold=config.evaluation.threshold
    )
    refiner = RefinementPredictor(
        refiner_path, device=device, threshold=config.evaluation.threshold
    )
    if baseline.model_type != "unet2d":
        raise ValueError(f"Baseline checkpoint must contain unet2d, got {baseline.model_type}")
    if segmentation.model_type != "unet25d":
        raise ValueError(
            f"Segmentation checkpoint must contain unet25d, got {segmentation.model_type}"
        )
    first_frames = make_evaluation_frames(records[0], config)
    first_window = first_frames[0].observed_window
    assert first_window is not None
    warm_up_predictors(
        baseline,
        segmentation,
        refiner,
        first_window,
        config.evaluation.warmup_runs,
    )
    output_directory.mkdir(parents=True)

    variants: list[tuple[str, str, float]] = [("clean", "clean", 0.0)]
    if config.evaluation.robustness:
        variants.extend(
            (category, severity_name, severity)
            for category in ROBUSTNESS_CATEGORIES
            for severity_name, severity in zip(
                config.evaluation.robustness_severity_names,
                config.evaluation.robustness_severities,
                strict=True,
            )
        )
    per_frame_rows: list[dict[str, Any]] = []
    per_case_rows: list[dict[str, Any]] = []
    calibration_rows: list[dict[str, Any]] = []
    risk_rows: list[dict[str, Any]] = []
    clean_threshold_cache: list[tuple[Any, ...]] = []
    example: dict[str, np.ndarray] | None = None
    clean_example: dict[str, np.ndarray] = {}
    for record in records:
        _, target = load_processed_case(record.image_path, mmap=True)
        for corruption, severity_name, severity in variants:
            frames = make_evaluation_frames(
                record,
                config,
                corruption=corruption,
                severity=severity,
            )
            outputs = (
                run_independent_system("2d_independent", frames, baseline, config),
                run_independent_system("25d_always_full", frames, segmentation, config),
                run_streaming_system("25d_propagate_reuse", frames, segmentation, None, config),
                run_streaming_system("echostream_adaptive", frames, segmentation, refiner, config),
            )
            for output in outputs:
                parameters, checkpoint_size = _system_resources(
                    output.system, baseline, segmentation, refiner
                )
                metrics = _case_metrics(output, target, config)
                per_case_rows.append(
                    {
                        "system": output.system,
                        "case_id": record.case_id,
                        "corruption": corruption,
                        "severity_name": severity_name,
                        "severity": severity,
                        **metrics,
                        "model_parameter_count": parameters,
                        "checkpoint_size_bytes": checkpoint_size,
                        "latency_values": [
                            float(row["total_latency_ms"]) for row in output.frame_rows
                        ],
                    }
                )
                per_frame_rows.extend(
                    _annotate_frame_rows(
                        output,
                        target,
                        record.case_id,
                        corruption,
                        severity_name,
                        severity,
                    )
                )
                if corruption == "clean":
                    confidence, accuracy, fraction = calibration_bins(
                        output.probability,
                        target,
                        bins=config.evaluation.reliability_bins,
                        validity=output.validity,
                    )
                    calibration_rows.extend(
                        {
                            "system": output.system,
                            "case_id": record.case_id,
                            "bin": index,
                            "confidence": float(confidence[index]),
                            "accuracy": float(accuracy[index]),
                            "fraction": float(fraction[index]),
                        }
                        for index in range(len(confidence))
                    )
                    curve = risk_coverage_curve(
                        output.probability,
                        target,
                        validity=output.validity,
                        points=config.evaluation.risk_coverage_points,
                    )
                    risk_rows.extend(
                        {
                            "system": output.system,
                            "case_id": record.case_id,
                            "coverage": float(coverage),
                            "risk": float(risk),
                            "selective_dice": float(selective),
                        }
                        for coverage, risk, selective in zip(
                            curve.coverage, curve.risk, curve.selective_dice, strict=True
                        )
                    )
            always_full = outputs[1]
            adaptive = outputs[3]
            if corruption == "clean":
                full_latencies = np.asarray(
                    [row["segmentation_latency_ms"] for row in always_full.frame_rows],
                    dtype=np.float64,
                )
                clean_threshold_cache.append(
                    cache_threshold_candidates(
                        frames,
                        always_full.probability,
                        full_latencies,
                        refiner,
                        config,
                    )
                )
                if record == records[0]:
                    clean_example = {
                        "clean_image": np.stack(
                            [
                                frame.image
                                if frame.observed_center_slice is None
                                else frame.observed_center_slice
                                for frame in frames
                            ]
                        ),
                        "clean_prediction": np.nan_to_num(adaptive.probability, nan=0.0),
                    }
            elif (
                corruption == "mixed"
                and severity_name == config.evaluation.robustness_severity_names[-1]
                and record == records[0]
            ):
                example = {
                    **clean_example,
                    "corrupted_image": np.stack(
                        [
                            frame.image
                            if frame.observed_center_slice is None
                            else frame.observed_center_slice
                            for frame in frames
                        ]
                    ),
                    "corrupted_prediction": np.nan_to_num(adaptive.probability, nan=0.0),
                }

    per_frame = pd.DataFrame(per_frame_rows)
    per_case_internal = pd.DataFrame(per_case_rows)
    aggregate = _aggregate_cases(per_case_internal, config)
    robustness = _robustness_table(aggregate)
    sweep_rows: list[dict[str, Any]] = []
    peak_memory = float(per_case_internal["peak_memory_mb"].max())
    for index, setting in enumerate(generate_sweep_configurations(config)):
        metrics = replay_threshold_configuration(
            tuple(clean_threshold_cache),
            setting,
            threshold=config.evaluation.threshold,
            peak_memory_mb=peak_memory,
        )
        sweep_rows.append(
            {
                "configuration_id": index,
                **metrics,
                "full_change_threshold": setting.controller.full_change_threshold,
                "refine_change_threshold": setting.controller.refine_change_threshold,
                "full_entropy_threshold": setting.controller.full_entropy_threshold,
                "refine_entropy_threshold": setting.controller.refine_entropy_threshold,
                "max_steps_since_full": setting.max_steps_since_full,
                "abstain_quality_threshold": setting.controller.abstain_quality_threshold,
                "threshold_configuration": json.dumps(
                    {
                        "controller": asdict(setting.controller),
                        "max_steps_since_full": setting.max_steps_since_full,
                    },
                    sort_keys=True,
                ),
            }
        )
    threshold_sweep = pd.DataFrame(sweep_rows)
    pareto = identify_pareto_front(threshold_sweep)
    calibration = pd.DataFrame(calibration_rows)
    risk = pd.DataFrame(risk_rows)
    per_case = per_case_internal.drop(columns=["latency_values"])
    tables = {
        "per_frame": per_frame,
        "per_case": per_case,
        "aggregate_metrics": aggregate,
        "robustness_metrics": robustness,
        "threshold_sweep": threshold_sweep,
        "pareto_front": pareto,
    }
    for table_name, table in tables.items():
        _assert_finite_table(table, table_name)
        table.to_csv(output_directory / f"{table_name}.csv", index=False)
    figures = create_evaluation_figures(
        output_directory,
        aggregate,
        per_case,
        robustness,
        threshold_sweep,
        pareto,
        calibration,
        risk,
        example,
    )
    summary_path = output_directory / "evaluation_summary.json"
    clean_aggregate = aggregate[aggregate["corruption"] == "clean"]
    summary = {
        "evaluation_name": name,
        "split": config.evaluation.split,
        "case_count": len(records),
        "systems": list(SYSTEM_NAMES),
        "robustness_categories": list(ROBUSTNESS_CATEGORIES)
        if config.evaluation.robustness
        else [],
        "severity_levels": list(config.evaluation.robustness_severity_names)
        if config.evaluation.robustness
        else [],
        "threshold_configuration_count": len(threshold_sweep),
        "threshold_sweep_cache_strategy": (
            "full, propagation, and refinement candidates computed once per clean frame; "
            "propagation candidates anchored to previous always-full predictions"
        ),
        "pareto_configuration_ids": [int(value) for value in pareto["configuration_id"]],
        "checkpoints": {
            "segmentation": str(segmentation_path),
            "baseline": str(baseline_path),
            "refiner": str(refiner_path),
        },
        "clean_metrics": clean_aggregate.to_dict(orient="records"),
        "results_are_measured": True,
    }
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    return EvaluationArtifacts(
        output_directory=output_directory,
        per_frame=output_directory / "per_frame.csv",
        per_case=output_directory / "per_case.csv",
        aggregate_metrics=output_directory / "aggregate_metrics.csv",
        robustness_metrics=output_directory / "robustness_metrics.csv",
        threshold_sweep=output_directory / "threshold_sweep.csv",
        pareto_front=output_directory / "pareto_front.csv",
        summary=summary_path,
        figures=figures,
    )
