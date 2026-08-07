"""Mask-refiner architecture, perturbation curriculum, optimization, and run tests."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, cast

import numpy as np
import pytest
import torch

from echostream.config import EchoStreamConfig, RefinementTrainingSettings, load_config
from echostream.data.manifest import save_manifest
from echostream.models.refinement import MaskRefiner
from echostream.models.segmentation import count_trainable_parameters
from echostream.training.losses import dice_bce_loss
from echostream.training.refinement import (
    RefinementRunResult,
    generate_perturbed_probability,
    train_refinement_run,
)
from echostream.types import CaseRecord


def _mask() -> np.ndarray:
    mask = np.zeros((48, 48), dtype=np.uint8)
    mask[8:20, 9:22] = 1
    mask[28:40, 29:43] = 1
    return mask


def test_refiner_stays_below_hard_parameter_limit() -> None:
    """Even the largest supported local architecture stays below 250,000 parameters."""
    model = MaskRefiner(channels=16, depth=5, max_parameters=250_000)
    assert count_trainable_parameters(model) < 250_000


def test_perturbed_mask_generation_is_deterministic_and_imperfect() -> None:
    """The same RNG seed reproduces a bounded prior containing combined mask defects."""
    settings = replace(
        RefinementTrainingSettings(),
        translation_probability=1.0,
        dilation_probability=1.0,
        erosion_probability=0.0,
        boundary_noise_probability=1.0,
        holes_probability=1.0,
        removed_components_probability=1.0,
        false_positive_probability=1.0,
        smoothing_probability=1.0,
        probability_noise_probability=1.0,
    )
    first = generate_perturbed_probability(_mask(), settings, np.random.default_rng(12))
    second = generate_perturbed_probability(_mask(), settings, np.random.default_rng(12))
    assert np.array_equal(first, second)
    assert first.dtype == np.float32
    assert first.shape == _mask().shape
    assert 0.0 <= first.min() <= first.max() <= 1.0
    assert not np.array_equal(first >= 0.5, _mask().astype(bool))


def test_one_refiner_optimization_step() -> None:
    """BCE-plus-soft-Dice loss backpropagates finite gradients through the residual refiner."""
    torch.manual_seed(8)
    model = MaskRefiner(channels=8, depth=3, dropout=0.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    image = torch.rand(2, 1, 32, 32)
    target = (image > 0.6).float()
    propagated = (0.8 * target + 0.1).clamp(0.0, 1.0)
    before = next(model.parameters()).detach().clone()
    logits = model(image, propagated)
    loss = dice_bce_loss(logits, target)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss)
    assert not torch.equal(before, next(model.parameters()).detach())


@pytest.fixture(scope="module")
def refiner_smoke_run(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[RefinementRunResult, EchoStreamConfig]:
    """Create four tiny processed cases and train one refiner epoch on CPU."""
    root = tmp_path_factory.mktemp("refiner-training")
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
        data=replace(base.data, manifest_name="refiner_cases.csv", case_cache_size=1),
        refiner=replace(base.refiner, channels=4, depth=3, dropout=0.0),
        refiner_training=replace(
            base.refiner_training,
            epochs=1,
            batch_size=1,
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
    rng = np.random.default_rng(23)
    for index, split in enumerate(("train", "train", "validation", "test")):
        image = rng.uniform(0.0, 0.25, (2, 32, 32)).astype(np.float32)
        mask = np.zeros((2, 32, 32), dtype=np.uint8)
        mask[:, 8 + index : 20 + index, 10:23] = 1
        image += 0.65 * mask
        path = processed_dir / f"case-{index}.npz"
        np.savez_compressed(path, image=image.astype(np.float16), mask=mask)
        records.append(CaseRecord(f"case-{index}", f"patient-{index}", path, None, split, 0))
    save_manifest(records, manifest_dir / "processed_refiner_cases.csv")
    result = train_refinement_run(
        config,
        torch.device("cpu"),
        run_name="refiner_one_epoch",
    )
    return result, config


def test_complete_one_epoch_refiner_run(
    refiner_smoke_run: tuple[RefinementRunResult, EchoStreamConfig],
) -> None:
    """A CPU smoke epoch writes run metadata, history, both checkpoints, and one figure."""
    result, _ = refiner_smoke_run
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
    expected = {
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
    assert expected <= set(checkpoint)
    assert checkpoint["model_type"] == "mask_refiner"


def test_refiner_checkpoint_reloads_equivalently(
    refiner_smoke_run: tuple[RefinementRunResult, EchoStreamConfig],
) -> None:
    """Restoring the saved model reproduces its deterministic CPU logits exactly."""
    result, config = refiner_smoke_run
    checkpoint = cast(
        dict[str, Any],
        torch.load(result.best_checkpoint, map_location="cpu", weights_only=False),
    )
    first = MaskRefiner(
        config.refiner.channels,
        config.refiner.depth,
        config.refiner.dropout,
        config.refiner.max_parameters,
    ).eval()
    second = MaskRefiner(
        config.refiner.channels,
        config.refiner.depth,
        config.refiner.dropout,
        config.refiner.max_parameters,
    ).eval()
    first.load_state_dict(checkpoint["model_state"])
    second.load_state_dict(checkpoint["model_state"])
    image = torch.full((1, 1, 32, 32), 0.4)
    propagated = torch.full_like(image, 0.6)
    with torch.inference_mode():
        assert torch.equal(first(image, propagated), second(image, propagated))
