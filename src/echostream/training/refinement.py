"""Run-scoped training and realistic imperfect-mask generation for the mask refiner."""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, TypedDict, cast

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.ndimage import (
    binary_dilation,
    binary_erosion,
    gaussian_filter,
    label,
)
from scipy.ndimage import (
    shift as ndi_shift,
)
from torch import nn
from torch.amp.grad_scaler import GradScaler
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from echostream.config import EchoStreamConfig, RefinementTrainingSettings
from echostream.data.dataset import SliceWindowDataset
from echostream.data.manifest import load_manifest, split_records
from echostream.models.refinement import MaskRefiner
from echostream.models.segmentation import count_trainable_parameters
from echostream.reproducibility import make_torch_generator, make_worker_init_fn, seed_everything
from echostream.training.losses import dice_bce_loss
from echostream.training.visualization import save_refinement_figure


class RefinementSample(TypedDict):
    """One current image, imperfect prior, target, and source location."""

    image: torch.Tensor
    propagated: torch.Tensor
    target: torch.Tensor
    case_id: str
    slice_index: int


@dataclass(frozen=True)
class RefinementRunResult:
    """Paths and measured outcome of a completed refinement training run."""

    run_directory: Path
    best_checkpoint: Path
    last_checkpoint: Path
    history_path: Path
    epochs_completed: int
    best_validation_dice: float
    parameter_count: int


def generate_perturbed_probability(
    target_mask: np.ndarray,
    settings: RefinementTrainingSettings,
    rng: np.random.Generator,
) -> np.ndarray:
    """Create a bounded imperfect mask using independent realistic perturbations."""
    if target_mask.ndim != 2:
        raise ValueError("Refinement masks must be two-dimensional")
    if not np.isfinite(target_mask).all():
        raise ValueError("Refinement masks must contain finite values")
    perturbed = target_mask > 0
    if settings.max_mask_shift and rng.random() < settings.translation_probability:
        shift_y = int(rng.integers(-settings.max_mask_shift, settings.max_mask_shift + 1))
        shift_x = int(rng.integers(-settings.max_mask_shift, settings.max_mask_shift + 1))
        perturbed = ndi_shift(
            perturbed.astype(np.uint8),
            shift=(shift_y, shift_x),
            order=0,
            mode="constant",
            cval=0,
            prefilter=False,
        ).astype(bool)
    if settings.morphology_radius and rng.random() < settings.dilation_probability:
        perturbed = binary_dilation(perturbed, iterations=settings.morphology_radius)
    if settings.morphology_radius and rng.random() < settings.erosion_probability:
        perturbed = binary_erosion(perturbed, iterations=settings.morphology_radius)
    if rng.random() < settings.boundary_noise_probability:
        boundary = binary_dilation(perturbed) ^ binary_erosion(perturbed)
        flips = boundary & (rng.random(perturbed.shape) < settings.boundary_flip_fraction)
        perturbed = np.logical_xor(perturbed, flips)
    if settings.max_holes and rng.random() < settings.holes_probability:
        foreground = np.argwhere(perturbed)
        if foreground.size:
            holes = int(rng.integers(1, settings.max_holes + 1))
            yy, xx = np.ogrid[: perturbed.shape[0], : perturbed.shape[1]]
            for _ in range(holes):
                center_y, center_x = foreground[int(rng.integers(0, len(foreground)))]
                radius = int(rng.integers(1, max(settings.max_blob_radius, 1) + 1))
                perturbed[(yy - center_y) ** 2 + (xx - center_x) ** 2 <= radius**2] = False
    if rng.random() < settings.removed_components_probability:
        components, count = label(perturbed)
        if count:
            selected = int(rng.integers(1, count + 1))
            perturbed[components == selected] = False
    if (
        settings.max_false_positive_blobs
        and settings.max_blob_radius
        and rng.random() < settings.false_positive_probability
    ):
        blobs = int(rng.integers(1, settings.max_false_positive_blobs + 1))
        yy, xx = np.ogrid[: perturbed.shape[0], : perturbed.shape[1]]
        for _ in range(blobs):
            center_y = int(rng.integers(0, perturbed.shape[0]))
            center_x = int(rng.integers(0, perturbed.shape[1]))
            radius = int(rng.integers(1, settings.max_blob_radius + 1))
            perturbed[(yy - center_y) ** 2 + (xx - center_x) ** 2 <= radius**2] = True
    probability = perturbed.astype(np.float32) * 0.90 + 0.05
    if settings.smoothing_sigma and rng.random() < settings.smoothing_probability:
        probability = gaussian_filter(probability, sigma=settings.smoothing_sigma).astype(
            np.float32
        )
    if settings.probability_noise_std and rng.random() < settings.probability_noise_probability:
        probability += rng.normal(
            0.0,
            settings.probability_noise_std,
            probability.shape,
        ).astype(np.float32)
    result: np.ndarray = np.asarray(np.clip(probability, 0.0, 1.0), dtype=np.float32)
    return result


class RefinementDataset(Dataset[RefinementSample]):
    """Wrap center-slice masks as image, perturbed-prior, and original-target samples."""

    def __init__(
        self,
        base: SliceWindowDataset,
        settings: RefinementTrainingSettings,
        *,
        seed: int,
        stochastic: bool,
    ) -> None:
        """Store the source dataset and deterministic or worker-seeded perturbation mode."""
        self.base = base
        self.settings = settings
        self.seed = seed
        self.stochastic = stochastic

    def __len__(self) -> int:
        """Return the underlying number of center slices."""
        return len(self.base)

    def __getitem__(self, item: int) -> RefinementSample:
        """Return a current slice, generated imperfect probability, and original target."""
        sample = self.base[item]
        window = sample["image"]
        target = sample["target"].to(dtype=torch.float32)
        random_seed = (
            int(torch.randint(0, 2**31 - 1, (1,)).item()) if self.stochastic else self.seed + item
        )
        prior = generate_perturbed_probability(
            target[0].numpy(),
            self.settings,
            np.random.default_rng(random_seed),
        )
        center = window.shape[0] // 2
        return {
            "image": window[center : center + 1],
            "propagated": torch.from_numpy(prior[None]),
            "target": target,
            "case_id": sample["case_id"],
            "slice_index": sample["slice_index"],
        }


def _safe_run_name(run_name: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", run_name):
        raise ValueError(
            "run_name must begin with an alphanumeric character and contain only "
            "letters, numbers, dots, underscores, or hyphens"
        )
    return run_name


def _build_loaders(config: EchoStreamConfig) -> tuple[DataLoader[Any], DataLoader[Any]]:
    manifest_path = (
        config.paths.resolve(config.paths.manifests) / f"processed_{config.data.manifest_name}"
    )
    records = load_manifest(manifest_path, allow_empty_splits=False)
    train_base = SliceWindowDataset(
        split_records(records, "train"),
        config.data.window_size,
        cache_in_memory=config.data.cache_in_memory,
        augment=False,
        case_cache_size=config.data.case_cache_size,
        padding_mode=config.data.window_padding,
        binary=True,
        min_foreground_pixels=config.preprocessing.min_foreground_pixels,
    )
    validation_base = SliceWindowDataset(
        split_records(records, "validation"),
        config.data.window_size,
        cache_in_memory=config.data.cache_in_memory,
        augment=False,
        case_cache_size=config.data.case_cache_size,
        padding_mode=config.data.window_padding,
        binary=True,
        min_foreground_pixels=config.preprocessing.min_foreground_pixels,
    )
    train_dataset = RefinementDataset(
        train_base,
        config.refiner_training,
        seed=config.seed,
        stochastic=True,
    )
    validation_dataset = RefinementDataset(
        validation_base,
        config.refiner_training,
        seed=config.seed + 10_000,
        stochastic=False,
    )
    weights = train_base.sampling_weights(config.data.foreground_sampling_probability)
    sampler = WeightedRandomSampler(
        weights,
        len(train_base),
        replacement=True,
        generator=make_torch_generator(config.seed),
    )
    worker_init = make_worker_init_fn(config.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.refiner_training.batch_size,
        sampler=sampler,
        num_workers=config.data.num_workers,
        worker_init_fn=worker_init,
        generator=make_torch_generator(config.seed),
        pin_memory=False,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=config.refiner_training.batch_size,
        shuffle=False,
        num_workers=config.data.num_workers,
        worker_init_fn=worker_init,
        generator=make_torch_generator(config.seed + 1),
        pin_memory=False,
    )
    return train_loader, validation_loader


def _hard_dice(logits: torch.Tensor, target: torch.Tensor, threshold: float) -> float:
    predicted = torch.sigmoid(logits) >= threshold
    expected = target > 0
    intersection = torch.sum(predicted & expected, dim=(1, 2, 3)).float()
    denominator = torch.sum(predicted, dim=(1, 2, 3)) + torch.sum(expected, dim=(1, 2, 3))
    scores = torch.where(
        denominator == 0,
        torch.ones_like(intersection),
        2.0 * intersection / denominator.clamp_min(1),
    )
    return float(scores.mean().cpu())


def _train_epoch(
    model: MaskRefiner,
    loader: DataLoader[Any],
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    config: EchoStreamConfig,
    device: torch.device,
    amp_enabled: bool,
) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_dice = 0.0
    batches = 0
    for sample in loader:
        image = sample["image"].to(device)
        propagated = sample["propagated"].to(device)
        target = sample["target"].to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
            logits = model(image, propagated)
            loss = dice_bce_loss(logits, target)
        scaler.scale(loss).backward()  # type: ignore[no-untyped-call]
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), config.refiner_training.gradient_clip_norm)
        scaler.step(optimizer)
        scaler.update()
        total_loss += float(loss.detach().cpu())
        total_dice += _hard_dice(logits.detach(), target, config.evaluation.threshold)
        batches += 1
    if batches == 0:
        raise ValueError("Refinement training loader produced no batches")
    return total_loss / batches, total_dice / batches


@torch.inference_mode()
def _validate_epoch(
    model: MaskRefiner,
    loader: DataLoader[Any],
    config: EchoStreamConfig,
    device: torch.device,
    epoch: int,
    sample_directory: Path,
) -> tuple[float, float, list[str]]:
    model.eval()
    total_loss = 0.0
    total_dice = 0.0
    batches = 0
    visualizations: list[str] = []
    for sample in loader:
        image = sample["image"].to(device)
        propagated = sample["propagated"].to(device)
        target = sample["target"].to(device)
        logits = model(image, propagated)
        loss = dice_bce_loss(logits, target)
        total_loss += float(loss.cpu())
        total_dice += _hard_dice(logits, target, config.evaluation.threshold)
        batches += 1
        probabilities = torch.sigmoid(logits)
        for sample_index in range(int(logits.shape[0])):
            if len(visualizations) >= config.refiner_training.validation_visualizations:
                break
            case_id = str(sample["case_id"][sample_index])
            slice_index = int(sample["slice_index"][sample_index])
            path = sample_directory / (f"epoch_{epoch:03d}_{case_id}_slice_{slice_index:04d}.png")
            saved = save_refinement_figure(
                image[sample_index, 0].cpu().numpy(),
                propagated[sample_index, 0].cpu().numpy(),
                target[sample_index, 0].cpu().numpy(),
                probabilities[sample_index, 0].cpu().numpy(),
                path,
                threshold=config.evaluation.threshold,
            )
            visualizations.append(str(saved))
    if batches == 0:
        raise ValueError("Refinement validation loader produced no batches")
    return total_loss / batches, total_dice / batches, visualizations


def _checkpoint_payload(
    model: MaskRefiner,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    scaler: GradScaler,
    config: EchoStreamConfig,
    epoch: int,
    best_metric: float,
    epochs_without_improvement: int,
    history: list[dict[str, float]],
    visualizations: list[str],
) -> dict[str, Any]:
    return {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": None if scheduler is None else scheduler.state_dict(),
        "scaler_state": scaler.state_dict(),
        "epoch": epoch,
        "best_metric": best_metric,
        "configuration": asdict(config),
        "class_mapping": {0: "background", 1: "foreground"},
        "model_type": "mask_refiner",
        "model_parameters": {
            "channels": config.refiner.channels,
            "depth": config.refiner.depth,
            "dropout": config.refiner.dropout,
            "max_parameters": config.refiner.max_parameters,
        },
        "random_seed": config.seed,
        "validation_visualizations": visualizations,
        "history": history,
        "epochs_without_improvement": epochs_without_improvement,
    }


def train_refinement_run(
    config: EchoStreamConfig,
    device: torch.device,
    *,
    run_name: str = "refiner_run",
    resume_from: str | Path | None = None,
) -> RefinementRunResult:
    """Train, validate, checkpoint, and summarize a lightweight refinement run."""
    seed_everything(config.seed, config.stream.deterministic_algorithms)
    selected_name = _safe_run_name(run_name)
    run_directory = config.paths.resolve("artifacts") / "runs" / selected_name
    sample_directory = run_directory / "sample_predictions"
    best_checkpoint = run_directory / "best.pt"
    last_checkpoint = run_directory / "last.pt"
    if resume_from is None and (best_checkpoint.exists() or last_checkpoint.exists()):
        raise FileExistsError(
            f"Run {selected_name!r} already has checkpoints at {run_directory}; "
            "choose another run name or pass --resume"
        )
    run_directory.mkdir(parents=True, exist_ok=True)
    sample_directory.mkdir(parents=True, exist_ok=True)
    configuration = asdict(config)
    run_configuration = {
        "run_name": selected_name,
        "model_type": "mask_refiner",
        "device": str(device),
        "configuration": configuration,
    }
    (run_directory / "config.yaml").write_text(
        yaml.safe_dump(run_configuration, sort_keys=False), encoding="utf-8"
    )
    (run_directory / "run_config.json").write_text(
        json.dumps(run_configuration, indent=2, default=str), encoding="utf-8"
    )
    model = MaskRefiner(
        channels=config.refiner.channels,
        depth=config.refiner.depth,
        dropout=config.refiner.dropout,
        max_parameters=config.refiner.max_parameters,
    ).to(device)
    parameter_count = count_trainable_parameters(model)
    train_loader, validation_loader = _build_loaders(config)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.refiner_training.learning_rate,
        weight_decay=config.refiner_training.weight_decay,
    )
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(config.refiner_training.epochs, 1),
        )
        if config.refiner_training.cosine_schedule
        else None
    )
    amp_enabled = config.refiner_training.mixed_precision and device.type == "cuda"
    scaler = GradScaler("cuda", enabled=amp_enabled)
    start_epoch = 1
    best_metric = float("-inf")
    epochs_without_improvement = 0
    history: list[dict[str, float]] = []
    resume_path: Path | None = None
    if resume_from is not None:
        resume_path = Path(resume_from).expanduser().resolve()
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint does not exist: {resume_path}")
        checkpoint = cast(
            dict[str, Any],
            torch.load(resume_path, map_location=device, weights_only=False),
        )
        if checkpoint.get("model_type") != "mask_refiner":
            raise ValueError("Resume checkpoint is not a mask_refiner checkpoint")
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        if scheduler is not None and checkpoint.get("scheduler_state") is not None:
            scheduler.load_state_dict(checkpoint["scheduler_state"])
        if checkpoint.get("scaler_state"):
            scaler.load_state_dict(checkpoint["scaler_state"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_metric = float(checkpoint.get("best_metric", float("-inf")))
        epochs_without_improvement = int(checkpoint.get("epochs_without_improvement", 0))
        history = [dict(row) for row in checkpoint.get("history", [])]
    if resume_path is not None and not best_checkpoint.exists():
        source_best = resume_path.parent / "best.pt"
        if source_best.is_file():
            shutil.copy2(source_best, best_checkpoint)
    for epoch in range(start_epoch, config.refiner_training.epochs + 1):
        epoch_start = perf_counter()
        train_loss, train_dice = _train_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            config,
            device,
            amp_enabled,
        )
        validation_loss, validation_dice, visualizations = _validate_epoch(
            model,
            validation_loader,
            config,
            device,
            epoch,
            sample_directory,
        )
        if scheduler is not None:
            scheduler.step()
        history.append(
            {
                "epoch": float(epoch),
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "train_loss": train_loss,
                "train_dice": train_dice,
                "validation_loss": validation_loss,
                "validation_dice": validation_dice,
                "epoch_seconds": perf_counter() - epoch_start,
            }
        )
        improved = validation_dice > best_metric
        if improved:
            best_metric = validation_dice
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        payload = _checkpoint_payload(
            model,
            optimizer,
            scheduler,
            scaler,
            config,
            epoch,
            best_metric,
            epochs_without_improvement,
            history,
            visualizations,
        )
        torch.save(payload, last_checkpoint)
        if improved:
            torch.save(payload, best_checkpoint)
        pd.DataFrame(history).to_csv(run_directory / "history.csv", index=False)
        print(
            f"epoch {epoch:03d}/{config.refiner_training.epochs:03d} "
            f"train_loss={train_loss:.4f} train_dice={train_dice:.4f} "
            f"val_loss={validation_loss:.4f} val_dice={validation_dice:.4f}"
        )
        if epochs_without_improvement >= config.refiner_training.early_stopping_patience:
            print(f"early stopping after epoch {epoch}")
            break
    if not history:
        if resume_path is None:
            raise RuntimeError("Refinement training completed without an epoch")
        if not last_checkpoint.exists():
            shutil.copy2(resume_path, last_checkpoint)
    if not best_checkpoint.exists():
        torch.save(
            _checkpoint_payload(
                model,
                optimizer,
                scheduler,
                scaler,
                config,
                int(history[-1]["epoch"]),
                best_metric,
                epochs_without_improvement,
                history,
                [],
            ),
            best_checkpoint,
        )
    history_path = run_directory / "history.csv"
    pd.DataFrame(history).to_csv(history_path, index=False)
    epochs_completed = int(history[-1]["epoch"])
    summary = {
        "run_name": selected_name,
        "model_type": "mask_refiner",
        "device": str(device),
        "epochs_completed": epochs_completed,
        "best_validation_dice": best_metric,
        "parameter_count": parameter_count,
        "best_checkpoint": str(best_checkpoint),
        "last_checkpoint": str(last_checkpoint),
    }
    (run_directory / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return RefinementRunResult(
        run_directory=run_directory,
        best_checkpoint=best_checkpoint,
        last_checkpoint=last_checkpoint,
        history_path=history_path,
        epochs_completed=epochs_completed,
        best_validation_dice=best_metric,
        parameter_count=parameter_count,
    )
