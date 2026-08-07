"""CPU-safe segmentation and refinement training loops."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from echostream.config import EchoStreamConfig
from echostream.data.dataset import SliceWindowDataset
from echostream.data.manifest import load_manifest, split_records
from echostream.models.refinement import MaskRefinementNet
from echostream.models.segmentation import TinyUNet25D
from echostream.reproducibility import make_torch_generator, make_worker_init_fn, seed_everything
from echostream.training.losses import dice_bce_loss, soft_dice_score


@dataclass(frozen=True)
class TrainingResult:
    """Training history and location of the best validation checkpoint."""

    checkpoint_path: Path
    epochs_completed: int
    best_validation_loss: float
    history: tuple[dict[str, float], ...]


class RefinementDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Derive current-image, imperfect-prior, and target triples from slice windows."""

    def __init__(self, base: SliceWindowDataset, max_mask_shift: int) -> None:
        """Wrap a segmentation dataset with bounded stochastic prior perturbations."""
        self.base = base
        self.max_mask_shift = max_mask_shift

    def __len__(self) -> int:
        """Return the underlying number of center slices."""
        return len(self.base)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return current image, shifted propagated prior, and target."""
        sample = self.base[item]
        window, target = sample["image"], sample["target"]
        if self.max_mask_shift:
            offsets = torch.randint(-self.max_mask_shift, self.max_mask_shift + 1, (2,))
            prior = torch.roll(target, (int(offsets[0]), int(offsets[1])), dims=(-2, -1))
        else:
            prior = target.clone()
        prior = (0.9 * prior + 0.05).clamp(0.0, 1.0)
        return window[window.shape[0] // 2 : window.shape[0] // 2 + 1], prior, target


def _weighted_sampler(
    dataset: SliceWindowDataset, probability: float, seed: int
) -> WeightedRandomSampler:
    weights = dataset.sampling_weights(probability)
    return WeightedRandomSampler(
        weights, len(dataset), replacement=True, generator=make_torch_generator(seed)
    )


def _make_loaders(
    config: EchoStreamConfig,
    batch_size: int,
    augment: bool,
    refinement_shift: int | None = None,
) -> tuple[DataLoader[Any], DataLoader[Any]]:
    manifest = (
        config.paths.resolve(config.paths.manifests) / f"processed_{config.data.manifest_name}"
    )
    records = load_manifest(manifest)
    train_base = SliceWindowDataset(
        split_records(records, "train"),
        config.data.window_size,
        cache_in_memory=config.data.cache_in_memory,
        augment=augment,
        case_cache_size=config.data.case_cache_size,
        padding_mode=config.data.window_padding,
        augmentation_settings=config.augmentation,
        min_foreground_pixels=config.preprocessing.min_foreground_pixels,
    )
    validation_base = SliceWindowDataset(
        split_records(records, "validation"),
        config.data.window_size,
        cache_in_memory=config.data.cache_in_memory,
        augment=False,
        case_cache_size=config.data.case_cache_size,
        padding_mode=config.data.window_padding,
        augmentation_settings=config.augmentation,
        min_foreground_pixels=config.preprocessing.min_foreground_pixels,
    )
    train_dataset: Dataset[Any] = train_base
    validation_dataset: Dataset[Any] = validation_base
    if refinement_shift is not None:
        train_dataset = RefinementDataset(train_base, refinement_shift)
        validation_dataset = RefinementDataset(validation_base, 0)
    worker_init = make_worker_init_fn(config.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=_weighted_sampler(
            train_base, config.data.foreground_sampling_probability, config.seed
        ),
        num_workers=config.data.num_workers,
        worker_init_fn=worker_init,
        generator=make_torch_generator(config.seed),
        pin_memory=False,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=config.data.num_workers,
        worker_init_fn=worker_init,
        generator=make_torch_generator(config.seed + 1),
        pin_memory=False,
    )
    return train_loader, validation_loader


def _run_epoch(
    model: nn.Module,
    loader: DataLoader[Any],
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    gradient_clip_norm: float,
    foreground_weight: float,
    refinement: bool,
) -> tuple[float, float]:
    model.train(optimizer is not None)
    total_loss = 0.0
    total_dice = 0.0
    batches = 0
    for batch in loader:
        if refinement:
            image, prior, target = (tensor.to(device) for tensor in batch)
            logits = model(image, prior)
        else:
            inputs = batch["image"].to(device)
            target = batch["target"].to(device)
            logits = model(inputs)
        loss = dice_bce_loss(logits, target, foreground_weight)
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()  # type: ignore[no-untyped-call]
            nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
            optimizer.step()
        total_loss += float(loss.detach().cpu())
        total_dice += float(soft_dice_score(logits.detach(), target).cpu())
        batches += 1
    if not batches:
        raise ValueError("Training or validation loader produced no batches")
    return total_loss / batches, total_dice / batches


def _fit(
    model: nn.Module,
    train_loader: DataLoader[Any],
    validation_loader: DataLoader[Any],
    device: torch.device,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    patience: int,
    gradient_clip_norm: float,
    foreground_weight: float,
    checkpoint_path: Path,
    config: EchoStreamConfig,
    refinement: bool,
) -> TrainingResult:
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    best_loss = float("inf")
    stale_epochs = 0
    history: list[dict[str, float]] = []
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs + 1):
        train_loss, train_dice = _run_epoch(
            model,
            train_loader,
            device,
            optimizer,
            gradient_clip_norm,
            foreground_weight,
            refinement,
        )
        with torch.inference_mode():
            validation_loss, validation_dice = _run_epoch(
                model,
                validation_loader,
                device,
                None,
                gradient_clip_norm,
                foreground_weight,
                refinement,
            )
        row = {
            "epoch": float(epoch),
            "train_loss": train_loss,
            "train_dice": train_dice,
            "validation_loss": validation_loss,
            "validation_dice": validation_dice,
        }
        history.append(row)
        if validation_loss < best_loss:
            best_loss = validation_loss
            stale_epochs = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "epoch": epoch,
                    "validation_loss": best_loss,
                    "config": asdict(config),
                    "history": history,
                },
                checkpoint_path,
            )
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break
    return TrainingResult(checkpoint_path, len(history), best_loss, tuple(history))


def train_segmentation(config: EchoStreamConfig, device: torch.device) -> TrainingResult:
    """Train the configured 2.5D segmenter and save its best checkpoint."""
    seed_everything(config.seed, config.stream.deterministic_algorithms)
    model = TinyUNet25D(
        window_size=config.data.window_size,
        base_channels=config.model.base_channels,
        dropout=config.model.dropout,
        num_classes=config.model.num_classes,
        max_parameters=config.model.max_parameters,
    )
    train_loader, validation_loader = _make_loaders(
        config,
        config.training.batch_size,
        config.training.augment,
    )
    return _fit(
        model,
        train_loader,
        validation_loader,
        device,
        config.training.epochs,
        config.training.learning_rate,
        config.training.weight_decay,
        config.training.early_stopping_patience,
        config.training.gradient_clip_norm,
        config.training.foreground_loss_weight,
        config.paths.resolve(config.paths.artifacts) / "segmentation.pt",
        config,
        False,
    )


def train_refinement(config: EchoStreamConfig, device: torch.device) -> TrainingResult:
    """Train the configured propagated-mask refiner and save its best checkpoint."""
    seed_everything(config.seed, config.stream.deterministic_algorithms)
    model = MaskRefinementNet(
        channels=config.refiner.channels,
        depth=config.refiner.depth,
        dropout=config.refiner.dropout,
        max_parameters=config.refiner.max_parameters,
    )
    train_loader, validation_loader = _make_loaders(
        config,
        config.refiner_training.batch_size,
        False,
        config.refiner_training.max_mask_shift,
    )
    return _fit(
        model,
        train_loader,
        validation_loader,
        device,
        config.refiner_training.epochs,
        config.refiner_training.learning_rate,
        config.refiner_training.weight_decay,
        config.refiner_training.early_stopping_patience,
        config.refiner_training.gradient_clip_norm,
        1.0,
        config.paths.resolve(config.paths.artifacts) / "refiner.pt",
        config,
        True,
    )


def load_models(
    config: EchoStreamConfig, device: torch.device
) -> tuple[TinyUNet25D, MaskRefinementNet]:
    """Construct configured models and load their local trained checkpoints."""
    segmentation = TinyUNet25D(
        config.data.window_size,
        config.model.base_channels,
        config.model.dropout,
        config.model.num_classes,
        config.model.max_parameters,
    )
    refiner = MaskRefinementNet(
        config.refiner.channels,
        config.refiner.depth,
        config.refiner.dropout,
        config.refiner.max_parameters,
    )
    artifact_dir = config.paths.resolve(config.paths.artifacts)
    segmentation_path = artifact_dir / "segmentation.pt"
    refiner_path = artifact_dir / "refiner.pt"
    if not segmentation_path.is_file() or not refiner_path.is_file():
        raise FileNotFoundError(
            "Trained checkpoints are required. Run echostream-train-segmentation and "
            "echostream-train-refiner first."
        )
    segmentation_state = torch.load(segmentation_path, map_location=device, weights_only=False)
    refiner_state = torch.load(refiner_path, map_location=device, weights_only=False)
    segmentation.load_state_dict(segmentation_state["model_state"])
    refiner.load_state_dict(refiner_state["model_state"])
    return segmentation, refiner
