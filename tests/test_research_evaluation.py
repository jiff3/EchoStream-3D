"""Research metrics, Pareto logic, and complete artifact-generation tests."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from echostream.config import EchoStreamConfig, load_config
from echostream.data.manifest import save_manifest
from echostream.evaluation.metrics import (
    average_symmetric_surface_distance,
    hausdorff_distance_95,
    segmentation_metrics,
    surface_dice,
)
from echostream.evaluation.pareto import identify_pareto_front, pareto_efficient
from echostream.evaluation.reliability import (
    brier_score,
    entropy_error_correlation,
    expected_calibration_error,
    negative_log_likelihood,
    risk_coverage_curve,
)
from echostream.evaluation.research import (
    ROBUSTNESS_CATEGORIES,
    build_robustness_table,
    run_research_evaluation,
)
from echostream.evaluation.statistics import latency_statistics
from echostream.evaluation.temporal import temporal_metrics
from echostream.models.refinement import MaskRefiner
from echostream.models.segmentation import build_segmentation_model
from echostream.types import CaseRecord


def test_segmentation_and_surface_metrics_with_empty_masks() -> None:
    """Overlap and surface metrics obey documented empty-mask conventions."""
    empty = np.zeros((3, 16, 16), dtype=np.uint8)
    metrics = segmentation_metrics(empty, empty)
    assert all(metrics[name] == 1.0 for name in ("dice", "iou", "precision", "recall"))
    assert hausdorff_distance_95(empty, empty) == 0.0
    assert average_symmetric_surface_distance(empty, empty) == 0.0
    assert surface_dice(empty, empty) == 1.0
    foreground = empty.copy()
    foreground[:, 5:9, 6:10] = 1
    assert np.isfinite(hausdorff_distance_95(empty, foreground))
    assert surface_dice(empty, foreground) == 0.0


def test_known_surface_distance_behavior() -> None:
    """A one-pixel translation has unit HD95 and zero-tolerance surface mismatch."""
    target = np.zeros((16, 16), dtype=np.uint8)
    prediction = np.zeros_like(target)
    target[5:9, 5:9] = 1
    prediction[5:9, 6:10] = 1
    assert hausdorff_distance_95(prediction, target) == pytest.approx(1.0)
    assert average_symmetric_surface_distance(prediction, target) > 0.0
    assert 0.0 < surface_dice(prediction, target, tolerance=0.0) < 1.0


def test_calibration_and_risk_coverage_metrics() -> None:
    """Perfect probabilities are calibrated and selective curves remain finite."""
    target = np.zeros((4, 8, 8), dtype=np.uint8)
    target[:, 2:6, 2:6] = 1
    probability = target.astype(np.float32)
    assert expected_calibration_error(probability, target, bins=5) == pytest.approx(0.0)
    assert brier_score(probability, target) == pytest.approx(0.0)
    assert negative_log_likelihood(probability, target) < 1e-5
    assert entropy_error_correlation(probability, target) == 0.0
    curve = risk_coverage_curve(probability, target, points=4)
    assert np.allclose(curve.risk, 0.0)
    assert np.allclose(curve.selective_dice, 1.0)
    assert curve.aurc == pytest.approx(0.0)


def test_temporal_metrics_and_invalid_frames() -> None:
    """Temporal summaries count flicker, appearance, and invalid coverage."""
    probability = np.zeros((3, 8, 8), dtype=np.float32)
    probability[1:, 2:5, 2:5] = 1.0
    mask = probability >= 0.5
    target = mask.copy()
    result = temporal_metrics(
        probability, mask, np.asarray([True, True, False]), ground_truth=target
    )
    assert result["consecutive_binary_difference"] > 0.0
    assert result["sudden_foreground_change_count"] == 1.0
    assert result["invalid_frame_rate"] == pytest.approx(1 / 3)
    assert 0.0 <= result["ground_truth_conditioned_consistency"] <= 1.0


def test_latency_percentiles() -> None:
    """Latency reporting exposes all requested percentiles and throughput."""
    result = latency_statistics([1.0, 2.0, 3.0, 4.0, 10.0])
    assert result["mean_latency_ms"] == 4.0
    assert result["median_latency_ms"] == 3.0
    assert result["p90_latency_ms"] == pytest.approx(7.6)
    assert result["p95_latency_ms"] == pytest.approx(8.8)
    assert result["p99_latency_ms"] == pytest.approx(9.76)
    assert result["frames_per_second"] == 250.0


def test_pareto_front_identification() -> None:
    """Dominated threshold configurations are excluded from the Pareto table."""
    frame = pd.DataFrame(
        {
            "configuration_id": [0, 1, 2],
            "mean_dice": [0.8, 0.7, 0.82],
            "p95_latency_ms": [10.0, 12.0, 12.0],
            "full_inference_rate": [0.5, 0.6, 0.7],
            "abstention_rate": [0.1, 0.2, 0.1],
            "peak_memory_mb": [100.0, 100.0, 100.0],
        }
    )
    assert pareto_efficient(frame).tolist() == [True, False, True]
    assert set(identify_pareto_front(frame)["configuration_id"]) == {0, 2}


def test_robustness_table_uses_clean_reference() -> None:
    """Robustness degradation is calculated from measured clean system rows."""
    aggregate = pd.DataFrame(
        {
            "system": ["example", "example"],
            "corruption": ["clean", "blur"],
            "severity_name": ["clean", "mild"],
            "severity": [0.0, 0.2],
            "dice_mean": [0.8, 0.6],
            "p95_latency_ms": [2.0, 2.5],
            "invalid_frame_rate_mean": [0.0, 0.1],
        }
    )
    robustness = build_robustness_table(aggregate)
    assert robustness.loc[0, "absolute_degradation"] == pytest.approx(0.2)
    assert robustness.loc[0, "relative_degradation"] == pytest.approx(0.25)
    assert len(ROBUSTNESS_CATEGORIES) == 8


def _save_segmentation_checkpoint(path: Path, model_type: str) -> None:
    model = build_segmentation_model(
        model_type,  # type: ignore[arg-type]
        window_size=5,
        base_channels=4,
        dropout=0.0,
        num_classes=1,
        max_parameters=5_000_000,
    )
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_type": model_type,
            "model_parameters": {
                "window_size": 5,
                "base_channels": 4,
                "dropout": 0.0,
                "num_classes": 1,
                "max_parameters": 5_000_000,
            },
            "class_mapping": {0: "background", 1: "foreground"},
            "random_seed": 7,
        },
        path,
    )


@pytest.fixture(scope="module")
def evaluation_fixture(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[EchoStreamConfig, Path, Path, Path]:
    """Create one tiny processed test case and three valid untrained checkpoints."""
    root = tmp_path_factory.mktemp("research-evaluation")
    base = load_config("configs/smoke.yaml")
    evaluation = replace(
        base.evaluation,
        robustness=False,
        bootstrap_samples=4,
        reliability_bins=4,
        risk_coverage_points=3,
        threshold_sweep_max_configs=1,
    )
    config = replace(
        base,
        paths=replace(
            base.paths,
            root=str(root),
            processed_data="data/processed",
            manifests="data/manifests",
            artifacts="artifacts",
        ),
        data=replace(base.data, manifest_name="evaluation_cases.csv"),
        evaluation=evaluation,
    )
    processed = config.paths.resolve(config.paths.processed_data)
    manifests = config.paths.resolve(config.paths.manifests)
    checkpoints = root / "checkpoints"
    processed.mkdir(parents=True)
    manifests.mkdir(parents=True)
    checkpoints.mkdir()
    image = np.linspace(0.0, 1.0, 4 * 64 * 64, dtype=np.float32).reshape(4, 64, 64)
    target = np.zeros_like(image, dtype=np.uint8)
    target[:, 20:42, 22:44] = 1
    case_path = processed / "case_test.npz"
    np.savez_compressed(case_path, image=image.astype(np.float16), mask=target)
    save_manifest(
        [CaseRecord("case_test", "patient_test", case_path, None, "test", 0)],
        manifests / "processed_evaluation_cases.csv",
    )
    segmentation_path = checkpoints / "unet25d.pt"
    baseline_path = checkpoints / "unet2d.pt"
    refiner_path = checkpoints / "refiner.pt"
    _save_segmentation_checkpoint(segmentation_path, "unet25d")
    _save_segmentation_checkpoint(baseline_path, "unet2d")
    refiner = MaskRefiner(channels=4, depth=3, dropout=0.0, max_parameters=250_000)
    torch.save(
        {
            "model_state": refiner.state_dict(),
            "model_type": "mask_refiner",
            "model_parameters": {
                "channels": 4,
                "depth": 3,
                "dropout": 0.0,
                "max_parameters": 250_000,
            },
        },
        refiner_path,
    )
    return config, segmentation_path, baseline_path, refiner_path


def _all_numbers_finite(value: Any) -> bool:
    if isinstance(value, dict):
        return all(_all_numbers_finite(item) for item in value.values())
    if isinstance(value, list):
        return all(_all_numbers_finite(item) for item in value)
    return not isinstance(value, float) or np.isfinite(value)


def test_complete_evaluation_file_creation_and_aggregation(
    evaluation_fixture: tuple[EchoStreamConfig, Path, Path, Path],
) -> None:
    """A tiny measured evaluation writes every table, summary, and required figure."""
    config, segmentation, baseline, refiner = evaluation_fixture
    artifacts = run_research_evaluation(
        config,
        segmentation,
        baseline,
        refiner,
        name="integration",
        device="cpu",
    )
    required = {
        "per_frame.csv",
        "per_case.csv",
        "aggregate_metrics.csv",
        "robustness_metrics.csv",
        "threshold_sweep.csv",
        "pareto_front.csv",
        "evaluation_summary.json",
        "figures",
    }
    assert required <= {path.name for path in artifacts.output_directory.iterdir()}
    assert len(artifacts.figures) == 10
    per_frame = pd.read_csv(artifacts.per_frame)
    per_case = pd.read_csv(artifacts.per_case)
    aggregate = pd.read_csv(artifacts.aggregate_metrics)
    assert set(per_frame["system"]) == {
        "2d_independent",
        "25d_always_full",
        "25d_propagate_reuse",
        "echostream_adaptive",
    }
    assert len(per_case) == 4
    assert np.all(aggregate["case_count"] == 1)
    for path in (
        artifacts.per_frame,
        artifacts.per_case,
        artifacts.aggregate_metrics,
        artifacts.robustness_metrics,
        artifacts.threshold_sweep,
        artifacts.pareto_front,
    ):
        table = pd.read_csv(path)
        numeric = table.select_dtypes(include=[np.number])
        assert numeric.empty or np.isfinite(numeric.to_numpy()).all()
    summary = json.loads(artifacts.summary.read_text(encoding="utf-8"))
    assert summary["results_are_measured"] is True
    assert _all_numbers_finite(summary)


def test_missing_checkpoint_or_dataset_creates_no_results(
    evaluation_fixture: tuple[EchoStreamConfig, Path, Path, Path],
) -> None:
    """Absent inputs fail before an evaluation directory can imply measured results."""
    config, segmentation, baseline, refiner = evaluation_fixture
    with pytest.raises(FileNotFoundError, match="checkpoint does not exist"):
        run_research_evaluation(
            config,
            "missing.pt",
            baseline,
            refiner,
            name="missing_checkpoint",
            device="cpu",
        )
    assert not (config.paths.resolve("artifacts") / "evaluations" / "missing_checkpoint").exists()
    missing_data_config = replace(
        config,
        data=replace(config.data, manifest_name="absent.csv"),
    )
    with pytest.raises(FileNotFoundError, match="Manifest does not exist"):
        run_research_evaluation(
            missing_data_config,
            segmentation,
            baseline,
            refiner,
            name="missing_dataset",
            device="cpu",
        )
    assert not (config.paths.resolve("artifacts") / "evaluations" / "missing_dataset").exists()
