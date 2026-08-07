"""Numerically safe binary and multiclass segmentation objectives."""

from __future__ import annotations

import torch
from torch.nn import functional as F


def soft_dice_score(
    logits: torch.Tensor,
    target: torch.Tensor,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    """Return mean binary soft Dice from logits, including empty masks safely."""
    if logits.shape != target.shape:
        raise ValueError("logits and target shapes must match")
    probability = torch.sigmoid(logits)
    target_float = target.to(dtype=probability.dtype)
    dimensions = tuple(range(1, probability.ndim))
    intersection = torch.sum(probability * target_float, dim=dimensions)
    denominator = torch.sum(probability + target_float, dim=dimensions)
    return torch.mean((2.0 * intersection + epsilon) / (denominator + epsilon))


def binary_soft_dice_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    """Return one minus binary soft Dice without empty-mask NaNs."""
    return 1.0 - soft_dice_score(logits, target, epsilon)


def dice_bce_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    foreground_weight: float = 1.0,
) -> torch.Tensor:
    """Return `0.5 * BCEWithLogits + 0.5 * binary soft Dice loss`."""
    if foreground_weight <= 0:
        raise ValueError("foreground_weight must be positive")
    if logits.shape != target.shape:
        raise ValueError("logits and target shapes must match")
    positive_weight = torch.tensor(
        foreground_weight,
        device=logits.device,
        dtype=logits.dtype,
    )
    target_float = target.to(dtype=logits.dtype)
    bce = F.binary_cross_entropy_with_logits(
        logits,
        target_float,
        pos_weight=positive_weight,
    )
    return 0.5 * bce + 0.5 * binary_soft_dice_loss(logits, target_float)


def multiclass_soft_dice_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    """Return macro soft Dice loss for integer multiclass targets."""
    if logits.ndim != 4 or logits.shape[1] < 2:
        raise ValueError("Multiclass logits must have shape [B, C>=2, H, W]")
    target_indices = target.squeeze(1) if target.ndim == 4 and target.shape[1] == 1 else target
    if target_indices.shape != logits.shape[:1] + logits.shape[2:]:
        raise ValueError("Multiclass target must have shape [B, H, W] or [B, 1, H, W]")
    target_indices = target_indices.long()
    if target_indices.numel() and (
        int(target_indices.min()) < 0 or int(target_indices.max()) >= logits.shape[1]
    ):
        raise ValueError("Multiclass target contains a class outside the logit channels")
    probability = torch.softmax(logits, dim=1)
    one_hot = F.one_hot(target_indices, num_classes=logits.shape[1]).permute(0, 3, 1, 2)
    one_hot = one_hot.to(dtype=probability.dtype)
    intersection = torch.sum(probability * one_hot, dim=(0, 2, 3))
    denominator = torch.sum(probability + one_hot, dim=(0, 2, 3))
    dice = (2.0 * intersection + epsilon) / (denominator + epsilon)
    return 1.0 - torch.mean(dice)


def multiclass_segmentation_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Combine cross-entropy and multiclass soft Dice losses."""
    target_indices = target.squeeze(1) if target.ndim == 4 and target.shape[1] == 1 else target
    cross_entropy = F.cross_entropy(logits, target_indices.long())
    return cross_entropy + multiclass_soft_dice_loss(logits, target_indices)


def segmentation_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    foreground_weight: float = 1.0,
) -> torch.Tensor:
    """Dispatch to binary or multiclass loss based on output channel count."""
    if logits.shape[1] == 1:
        return dice_bce_loss(logits, target, foreground_weight)
    return multiclass_segmentation_loss(logits, target)
