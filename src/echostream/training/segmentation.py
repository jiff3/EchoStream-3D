"""Run-scoped deterministic segmentation training, validation, and checkpointing."""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, cast

import pandas as pd
import torch
import yaml
from torch import nn
from torch.amp.grad_scaler import GradScaler
from torch.utils.data import DataLoader, WeightedRandomSampler

from echostream.config import EchoStreamConfig
from echostream.data.dataset import SliceWindowDataset
from echostream.data.manifest import load_manifest, split_records
from echostream.models.segmentation import (
    CompactUNet,
    SegmentationModelType,
    build_segmentation_model,
    count_trainable_parameters,
    prepare_model_input,
)
from echostream.reproducibility import make_torch_generator, make_worker_init_fn, seed_everything
from echostream.training.losses import segmentation_loss
from echostream.training.visualization import save_validation_figure


@dataclass(frozen=True)
class SegmentationRunResult:
    """Paths and measured outcome of a completed segmentation training run."""

    run_directory: Path
    best_checkpoint: Path
    last_checkpoint: Path
    history_path: Path
    epochs_completed: int
    best_validation_dice: float
    parameter_count: int


def _safe_run_name(run_name: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", run_name):
        raise ValueError(
            "run_name must begin with an alphanumeric character and contain only "
            "letters, numbers, dots, underscores, or hyphens"
        )
    return run_name


def _build_loaders(
    config: EchoStreamConfig,
) -> tuple[DataLoader[Any], DataLoader[Any]]:
    manifest_path = (
        config.paths.resolve(config.paths.manifests) / f"processed_{config.data.manifest_name}"
    )
    records = load_manifest(manifest_path, allow_empty_splits=False)
    binary = config.model.num_classes == 1
    train_dataset = SliceWindowDataset(
        split_records(records, "train"),
        config.data.window_size,
        cache_in_memory=config.data.cache_in_memory,
        augment=config.training.augment,
        case_cache_size=config.data.case_cache_size,
        padding_mode=config.data.window_padding,
        augmentation_settings=config.augmentation,
        binary=binary,
        min_foreground_pixels=config.preprocessing.min_foreground_pixels,
    )
    validation_dataset = SliceWindowDataset(
        split_records(records, "validation"),
        config.data.window_size,
        cache_in_memory=config.data.cache_in_memory,
        augment=False,
        case_cache_size=config.data.case_cache_size,
        padding_mode=config.data.window_padding,
        augmentation_settings=config.augmentation,
        binary=binary,
        min_foreground_pixels=config.preprocessing.min_foreground_pixels,
    )
    weights = train_dataset.sampling_weights(config.data.foreground_sampling_probability)
    sampler = WeightedRandomSampler(
        weights,
        len(train_dataset),
        replacement=True,
        generator=make_torch_generator(config.seed),
    )
    worker_init = make_worker_init_fn(config.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        sampler=sampler,
        num_workers=config.data.num_workers,
        worker_init_fn=worker_init,
        generator=make_torch_generator(config.seed),
        pin_memory=False,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=config.data.num_workers,
        worker_init_fn=worker_init,
        generator=make_torch_generator(config.seed + 1),
        pin_memory=False,
    )
    return train_loader, validation_loader


def _hard_dice(logits: torch.Tensor, target: torch.Tensor, threshold: float) -> float:
    if logits.shape[1] == 1:
        predicted = torch.sigmoid(logits) >= threshold
        expected = target > 0
        intersection = torch.sum(predicted & expected, dim=(1, 2, 3)).float()
        denominator = torch.sum(predicted, dim=(1, 2, 3)) + torch.sum(expected, dim=(1, 2, 3))
        dice = torch.where(
            denominator == 0,
            torch.ones_like(intersection),
            2.0 * intersection / denominator.clamp_min(1),
        )
        return float(dice.mean().cpu())
    predicted_labels = torch.argmax(logits, dim=1)
    expected_labels = target.squeeze(1).long()
    class_scores: list[torch.Tensor] = []
    for label in range(1, logits.shape[1]):
        predicted = predicted_labels == label
        expected = expected_labels == label
        intersection = torch.sum(predicted & expected, dim=(1, 2)).float()
        denominator = torch.sum(predicted, dim=(1, 2)) + torch.sum(expected, dim=(1, 2))
        class_scores.append(
            torch.where(
                denominator == 0,
                torch.ones_like(intersection),
                2.0 * intersection / denominator.clamp_min(1),
            )
        )
    if not class_scores:
        return 1.0
    return float(torch.stack(class_scores).mean().cpu())


def _train_epoch(
    model: CompactUNet,
    loader: DataLoader[Any],
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    config: EchoStreamConfig,
    model_type: SegmentationModelType,
    device: torch.device,
    amp_enabled: bool,
) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_dice = 0.0
    batches = 0
    for sample in loader:
        inputs = prepare_model_input(
            sample["image"].to(device), model_type, config.data.window_size
        )
        target = sample["target"].to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
            logits = model(inputs)
            loss = segmentation_loss(
                logits,
                target,
                foreground_weight=config.training.foreground_loss_weight,
            )
        scaler.scale(loss).backward()  # type: ignore[no-untyped-call]
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), config.training.gradient_clip_norm)
        scaler.step(optimizer)
        scaler.update()
        total_loss += float(loss.detach().cpu())
        total_dice += _hard_dice(logits.detach(), target, config.evaluation.threshold)
        batches += 1
    if batches == 0:
        raise ValueError("Training loader produced no batches")
    return total_loss / batches, total_dice / batches


@torch.inference_mode()
def _validate_epoch(
    model: CompactUNet,
    loader: DataLoader[Any],
    config: EchoStreamConfig,
    model_type: SegmentationModelType,
    device: torch.device,
    epoch: int,
    sample_directory: Path,
) -> tuple[float, float, list[str]]:
    model.eval()
    total_loss = 0.0
    total_dice = 0.0
    batches = 0
    visualizations: list[str] = []
    visual_limit = config.training.validation_visualizations
    for sample in loader:
        full_window = sample["image"].to(device)
        inputs = prepare_model_input(full_window, model_type, config.data.window_size)
        target = sample["target"].to(device)
        logits = model(inputs)
        loss = segmentation_loss(
            logits,
            target,
            foreground_weight=config.training.foreground_loss_weight,
        )
        total_loss += float(loss.cpu())
        total_dice += _hard_dice(logits, target, config.evaluation.threshold)
        batches += 1
        probabilities = (
            torch.sigmoid(logits) if logits.shape[1] == 1 else torch.softmax(logits, dim=1)
        )
        batch_size = int(logits.shape[0])
        for sample_index in range(batch_size):
            if len(visualizations) >= visual_limit:
                break
            center = full_window[sample_index, full_window.shape[1] // 2].cpu().numpy()
            target_image = target[sample_index, 0].cpu().numpy()
            if logits.shape[1] == 1:
                probability_image = probabilities[sample_index, 0].cpu().numpy()
                prediction_image = probability_image >= config.evaluation.threshold
            else:
                probability_image = (1.0 - probabilities[sample_index, 0]).cpu().numpy()
                prediction_image = torch.argmax(probabilities[sample_index], dim=0).cpu().numpy()
            case_id = str(sample["case_id"][sample_index])
            slice_index = int(sample["slice_index"][sample_index])
            filename = f"epoch_{epoch:03d}_{case_id}_slice_{slice_index:04d}.png"
            path = save_validation_figure(
                center,
                target_image,
                probability_image,
                prediction_image,
                sample_directory / filename,
            )
            visualizations.append(str(path.relative_to(sample_directory.parent)))
    if batches == 0:
        raise ValueError("Validation loader produced no batches")
    return total_loss / batches, total_dice / batches, visualizations


def _model_parameters(config: EchoStreamConfig) -> dict[str, int | float]:
    return {
        "window_size": config.data.window_size,
        "base_channels": config.model.base_channels,
        "dropout": config.model.dropout,
        "num_classes": config.model.num_classes,
        "max_parameters": config.model.max_parameters,
    }


def _checkpoint_payload(
    model: CompactUNet,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    scaler: GradScaler,
    config: EchoStreamConfig,
    model_type: SegmentationModelType,
    epoch: int,
    best_metric: float,
    epochs_without_improvement: int,
    history: Sequence[dict[str, float]],
    visualizations: Sequence[str],
) -> dict[str, Any]:
    class_mapping = {index: name for index, name in enumerate(config.model.class_names)}
    return {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": None if scheduler is None else scheduler.state_dict(),
        "scaler_state": scaler.state_dict(),
        "epoch": epoch,
        "best_metric": best_metric,
        "epochs_without_improvement": epochs_without_improvement,
        "configuration": asdict(config),
        "class_mapping": class_mapping,
        "model_type": model_type,
        "model_parameters": _model_parameters(config),
        "random_seed": config.seed,
        "validation_visualizations": list(visualizations),
        "history": list(history),
    }


def train_segmentation_run(
    config: EchoStreamConfig,
    device: torch.device,
    *,
    model_type: SegmentationModelType = "unet25d",
    run_name: str = "unet25d_run",
    resume_from: str | Path | None = None,
) -> SegmentationRunResult:
    """Train a segmentation model and persist a complete local run directory."""
    seed_everything(config.seed, config.stream.deterministic_algorithms)
    run_name = _safe_run_name(run_name)
    run_directory = config.paths.resolve("artifacts") / "runs" / run_name
    history_path = run_directory / "history.csv"
    best_path = run_directory / "best.pt"
    last_path = run_directory / "last.pt"
    sample_directory = run_directory / "sample_predictions"
    if resume_from is None and (best_path.exists() or last_path.exists()):
        raise FileExistsError(
            f"Run {run_name!r} already has checkpoints at {run_directory}; "
            "choose another run name or pass --resume"
        )
    sample_directory.mkdir(parents=True, exist_ok=True)
    model = build_segmentation_model(
        model_type,
        window_size=config.data.window_size,
        base_channels=config.model.base_channels,
        dropout=config.model.dropout,
        num_classes=config.model.num_classes,
        max_parameters=config.model.max_parameters,
    ).to(device)
    parameter_count = count_trainable_parameters(model)
    train_loader, validation_loader = _build_loaders(config)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, config.training.epochs),
        )
        if config.training.cosine_schedule
        else None
    )
    amp_enabled = config.training.mixed_precision and device.type == "cuda"
    scaler = GradScaler("cuda", enabled=amp_enabled)
    history: list[dict[str, float]] = []
    start_epoch = 1
    best_metric = -1.0
    epochs_without_improvement = 0
    if resume_from is not None:
        resume_path = Path(resume_from).expanduser().resolve()
        checkpoint = cast(
            dict[str, Any],
            torch.load(resume_path, map_location=device, weights_only=False),
        )
        if checkpoint.get("model_type") != model_type:
            raise ValueError("Resume checkpoint model type differs from the requested model")
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        if scheduler is not None and checkpoint.get("scheduler_state") is not None:
            scheduler.load_state_dict(checkpoint["scheduler_state"])
        if checkpoint.get("scaler_state"):
            scaler.load_state_dict(checkpoint["scaler_state"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_metric = float(checkpoint["best_metric"])
        epochs_without_improvement = int(checkpoint.get("epochs_without_improvement", 0))
        history = [
            {str(key): float(value) for key, value in row.items()}
            for row in checkpoint.get("history", [])
        ]
        if not best_path.is_file():
            source_best = resume_path.parent / "best.pt"
            if source_best.is_file():
                shutil.copy2(source_best, best_path)
            else:
                torch.save(checkpoint, best_path)
        if not last_path.is_file():
            torch.save(checkpoint, last_path)

    run_config = {
        "run_name": run_name,
        "model_type": model_type,
        "device": str(device),
        "parameter_count": parameter_count,
        "configuration": asdict(config),
    }
    (run_directory / "config.yaml").write_text(
        yaml.safe_dump(run_config, sort_keys=False),
        encoding="utf-8",
    )
    (run_directory / "run_config.json").write_text(
        json.dumps(run_config, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    epochs_completed = start_epoch - 1
    for epoch in range(start_epoch, config.training.epochs + 1):
        epoch_start = perf_counter()
        train_loss, train_dice = _train_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            config,
            model_type,
            device,
            amp_enabled,
        )
        validation_loss, validation_dice, visualizations = _validate_epoch(
            model,
            validation_loader,
            config,
            model_type,
            device,
            epoch,
            sample_directory,
        )
        learning_rate = float(optimizer.param_groups[0]["lr"])
        if scheduler is not None:
            scheduler.step()
        row = {
            "epoch": float(epoch),
            "train_loss": train_loss,
            "train_dice": train_dice,
            "validation_loss": validation_loss,
            "validation_dice": validation_dice,
            "learning_rate": learning_rate,
            "epoch_seconds": perf_counter() - epoch_start,
        }
        history.append(row)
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
            model_type,
            epoch,
            best_metric,
            epochs_without_improvement,
            history,
            visualizations,
        )
        torch.save(payload, last_path)
        if improved:
            torch.save(payload, best_path)
        pd.DataFrame(history).to_csv(history_path, index=False)
        epochs_completed = epoch
        print(
            f"epoch {epoch:03d}/{config.training.epochs:03d} "
            f"train_loss={train_loss:.4f} train_dice={train_dice:.4f} "
            f"val_loss={validation_loss:.4f} val_dice={validation_dice:.4f} "
            f"lr={learning_rate:.6g}",
            flush=True,
        )
        if epochs_without_improvement >= config.training.early_stopping_patience:
            print(
                f"early stopping after {epoch} epochs without validation Dice improvement",
                flush=True,
            )
            break
    if not best_path.is_file() or not last_path.is_file():
        raise RuntimeError(
            "No checkpoints were written; increase training.epochs beyond the resume epoch"
        )
    summary = {
        "run_name": run_name,
        "model_type": model_type,
        "device": str(device),
        "random_seed": config.seed,
        "parameter_count": parameter_count,
        "epochs_completed": epochs_completed,
        "best_validation_dice": best_metric,
        "best_checkpoint": str(best_path),
        "last_checkpoint": str(last_path),
    }
    (run_directory / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return SegmentationRunResult(
        run_directory=run_directory,
        best_checkpoint=best_path,
        last_checkpoint=last_path,
        history_path=history_path,
        epochs_completed=epochs_completed,
        best_validation_dice=best_metric,
        parameter_count=parameter_count,
    )
