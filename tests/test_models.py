"""Compact-model shape and budget tests."""

import pytest
import torch

from echostream.models.refinement import MaskRefinementNet
from echostream.models.segmentation import (
    IndependentUNet2D,
    TinyUNet25D,
    count_trainable_parameters,
)


def test_segmentation_shape_and_parameter_budget() -> None:
    """The smoke segmenter preserves spatial shape within its budget."""
    model = TinyUNet25D(window_size=5, base_channels=8, dropout=0.0, max_parameters=1_000_000)
    output = model(torch.zeros(1, 5, 64, 64))
    assert output.shape == (1, 1, 64, 64)
    assert count_trainable_parameters(model) < 1_000_000


def test_refiner_shape_and_parameter_budget() -> None:
    """The refiner maps aligned image/prior tensors to one logit map."""
    model = MaskRefinementNet(channels=4, depth=3, dropout=0.0, max_parameters=100_000)
    image = torch.zeros(1, 1, 32, 32)
    output = model(image, torch.full_like(image, 0.5))
    assert output.shape == image.shape
    assert count_trainable_parameters(model) < 100_000


def test_independent_2d_shape() -> None:
    """The independent baseline maps one center slice to class logits."""
    model = IndependentUNet2D(base_channels=8, num_classes=3, max_parameters=1_000_000)
    assert model(torch.zeros(2, 1, 64, 64)).shape == (2, 3, 64, 64)


def test_parameter_limit_is_enforced() -> None:
    """Model construction fails when configuration understates its parameter budget."""
    with pytest.raises(ValueError, match="configured limit"):
        TinyUNet25D(window_size=5, base_channels=16, max_parameters=100)
