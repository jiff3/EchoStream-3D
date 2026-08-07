"""Run-directory, checkpoint reload, and standalone predictor integration tests."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any, cast

import numpy as np
import pytest
import torch

from echostream.config import EchoStreamConfig, load_config
from echostream.data.manifest import save_manifest
from echostream.models.inference import SegmentationPredictor
from echostream.training.segmentation import SegmentationRunResult, train_segmentation_run
from echostream.types import CaseRecord


@pytest.fixture(scope="module")
def smoke_run(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[SegmentationRunResult, EchoStreamConfig]:
    """Create a tiny deterministic processed dataset and run one CPU epoch."""
    root = tmp_path_factory.mktemp("segmentation-training")
    base = load_config("configs/smoke.yaml")
    config = replace(
        base,
        paths=replace(
            base.paths,
            root=str(root),
            processed_data="data/processed",
            manifests="data/manifests",
            artifacts="artifacts",
        ),
        data=replace(
            base.data,
            manifest_name="training_cases.csv",
            case_cache_size=1,
        ),
        model=replace(
            base.model,
            base_channels=8,
            dropout=0.1,
            max_parameters=1_000_000,
        ),
        training=replace(
            base.training,
            epochs=1,
            batch_size=1,
            augment=False,
            cosine_schedule=True,
            mixed_precision=False,
            validation_visualizations=1,
        ),
    )
    processed_dir = config.paths.resolve(config.paths.processed_data)
    manifest_dir = config.paths.resolve(config.paths.manifests)
    processed_dir.mkdir(parents=True)
    manifest_dir.mkdir(parents=True)
    records: list[CaseRecord] = []
    rng = np.random.default_rng(11)
    for index, split in enumerate(("train", "train", "validation", "test")):
        image = rng.uniform(0.0, 0.3, (2, 64, 64)).astype(np.float32)
        mask = np.zeros((2, 64, 64), dtype=np.uint8)
        mask[:, 18 + index : 38 + index, 20:42] = 1
        image += 0.6 * mask
        path = processed_dir / f"case-{index}.npz"
        np.savez_compressed(path, image=image.astype(np.float16), mask=mask)
        records.append(CaseRecord(f"case-{index}", f"patient-{index}", path, None, split, 0))
    save_manifest(records, manifest_dir / "processed_training_cases.csv")
    result = train_segmentation_run(
        config,
        torch.device("cpu"),
        model_type="unet25d",
        run_name="one_epoch_smoke",
    )
    return result, config


def test_complete_one_epoch_run_artifacts(
    smoke_run: tuple[SegmentationRunResult, EchoStreamConfig],
) -> None:
    """One epoch creates the required run tree and full checkpoint payload."""
    result, _ = smoke_run
    assert result.epochs_completed == 1
    required = {
        "config.yaml",
        "history.csv",
        "best.pt",
        "last.pt",
        "summary.json",
        "sample_predictions",
    }
    assert required <= {path.name for path in result.run_directory.iterdir()}
    assert len(list((result.run_directory / "sample_predictions").glob("*.png"))) == 1
    checkpoint = cast(
        dict[str, Any],
        torch.load(result.best_checkpoint, map_location="cpu", weights_only=False),
    )
    expected_keys = {
        "model_state",
        "optimizer_state",
        "scheduler_state",
        "epoch",
        "best_metric",
        "configuration",
        "class_mapping",
        "model_type",
        "random_seed",
        "validation_visualizations",
    }
    assert expected_keys <= set(checkpoint)
    summary = json.loads((result.run_directory / "summary.json").read_text(encoding="utf-8"))
    assert summary["epochs_completed"] == 1


def test_checkpoint_reload_and_prediction_equivalence(
    smoke_run: tuple[SegmentationRunResult, EchoStreamConfig],
) -> None:
    """Two independently reloaded predictors return equivalent CPU outputs."""
    result, config = smoke_run
    first = SegmentationPredictor(result.best_checkpoint, device="cpu")
    second = SegmentationPredictor(result.best_checkpoint, device="cpu")
    values = np.linspace(
        0.0,
        1.0,
        config.data.window_size * 64 * 64,
        dtype=np.float32,
    ).reshape(config.data.window_size, 64, 64)
    first_output = first.predict(values)
    second_output = second.predict(torch.from_numpy(values))
    assert first_output.device == "cpu"
    assert first_output.logits.shape == (1, 1, 64, 64)
    assert np.array_equal(first_output.logits, second_output.logits)
    assert np.array_equal(first_output.probabilities, second_output.probabilities)
    assert np.array_equal(first_output.masks, second_output.masks)


def test_deterministic_and_mc_dropout_inference(
    smoke_run: tuple[SegmentationRunResult, EchoStreamConfig],
) -> None:
    """Evaluation inference is deterministic and seeded MC dropout is repeatable."""
    result, config = smoke_run
    predictor = SegmentationPredictor(result.best_checkpoint, device="cpu")
    values = np.full((config.data.window_size, 64, 64), 0.5, dtype=np.float32)
    deterministic_a = predictor.predict(values)
    deterministic_b = predictor.predict(values)
    assert np.array_equal(deterministic_a.logits, deterministic_b.logits)
    mc_a = predictor.predict(values, mc_samples=2, seed=7)
    mc_b = predictor.predict(values, mc_samples=2, seed=7)
    assert np.array_equal(mc_a.probabilities, mc_b.probabilities)


def test_predictor_rejects_unnormalized_input(
    smoke_run: tuple[SegmentationRunResult, EchoStreamConfig],
) -> None:
    """Inference reports inputs outside the preprocessing normalization contract."""
    result, config = smoke_run
    predictor = SegmentationPredictor(result.best_checkpoint, device="cpu")
    invalid = np.full((config.data.window_size, 64, 64), 2.0, dtype=np.float32)
    with pytest.raises(ValueError, match="normalized input"):
        predictor.predict(invalid)


def test_resume_restores_state_and_continues_epoch(
    smoke_run: tuple[SegmentationRunResult, EchoStreamConfig],
) -> None:
    """Resume restores full state and continues from the following epoch."""
    initial, config = smoke_run
    resumed_config = replace(
        config,
        training=replace(config.training, epochs=2),
    )
    resumed = train_segmentation_run(
        resumed_config,
        torch.device("cpu"),
        model_type="unet25d",
        run_name="resumed_smoke",
        resume_from=initial.last_checkpoint,
    )
    assert resumed.epochs_completed == 2
    assert (
        len(np.atleast_1d(np.genfromtxt(resumed.history_path, delimiter=",", skip_header=1))) == 2
    )
