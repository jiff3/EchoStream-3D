"""Losses and reproducible local segmentation/refinement training workflows."""

from echostream.training.engine import TrainingResult
from echostream.training.losses import (
    binary_soft_dice_loss,
    dice_bce_loss,
    multiclass_segmentation_loss,
    multiclass_soft_dice_loss,
    segmentation_loss,
    soft_dice_score,
)
from echostream.training.refinement import (
    RefinementDataset,
    RefinementRunResult,
    generate_perturbed_probability,
    train_refinement_run,
)
from echostream.training.segmentation import (
    SegmentationRunResult,
    train_segmentation_run,
)

train_segmentation = train_segmentation_run
train_refinement = train_refinement_run

__all__ = [
    "RefinementDataset",
    "RefinementRunResult",
    "SegmentationRunResult",
    "TrainingResult",
    "binary_soft_dice_loss",
    "dice_bce_loss",
    "generate_perturbed_probability",
    "multiclass_segmentation_loss",
    "multiclass_soft_dice_loss",
    "segmentation_loss",
    "soft_dice_score",
    "train_refinement",
    "train_refinement_run",
    "train_segmentation",
    "train_segmentation_run",
]
