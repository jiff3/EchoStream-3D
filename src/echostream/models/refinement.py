"""Very small residual current-image and propagated-mask refinement network."""

from __future__ import annotations

import math

import torch
from torch import nn

from echostream.models.segmentation import count_trainable_parameters


def _normalization_groups(channels: int) -> int:
    for groups in (8, 4, 2):
        if channels % groups == 0:
            return groups
    return 1


class RefinementBlock(nn.Module):
    """Two-convolution residual block with group normalization and spatial dropout."""

    def __init__(self, channels: int, dropout: float) -> None:
        """Build one shape-preserving refinement block."""
        super().__init__()
        groups = _normalization_groups(channels)
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, channels),
            nn.SiLU(inplace=True),
            nn.Dropout2d(dropout),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, channels),
        )
        self.activation = nn.SiLU(inplace=True)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """Apply a local residual correction while preserving tensor shape."""
        result: torch.Tensor = self.activation(values + self.layers(values))
        return result


class MaskRefiner(nn.Module):
    """Predict a residual correction to propagated-mask logits from two input channels."""

    def __init__(
        self,
        channels: int = 8,
        depth: int = 3,
        dropout: float = 0.05,
        max_parameters: int = 250_000,
    ) -> None:
        """Build three to five compact residual blocks and enforce the parameter budget."""
        super().__init__()
        if channels < 4:
            raise ValueError("Refiner channels must be at least 4")
        if not 3 <= depth <= 5:
            raise ValueError("Refiner depth must be between 3 and 5 blocks")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("Refiner dropout must be in [0, 1)")
        if not 1 <= max_parameters <= 250_000:
            raise ValueError("Refiner parameter budget must be between 1 and 250000")
        groups = _normalization_groups(channels)
        self.stem = nn.Sequential(
            nn.Conv2d(2, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, channels),
            nn.SiLU(inplace=True),
        )
        self.blocks = nn.Sequential(*(RefinementBlock(channels, dropout) for _ in range(depth)))
        self.output = nn.Conv2d(channels, 1, kernel_size=1)
        self.channels = channels
        self.depth = depth
        self.dropout = dropout
        self.max_parameters = max_parameters
        self.apply(self._initialize)
        parameters = count_trainable_parameters(self)
        if parameters >= 250_000 or parameters > max_parameters:
            raise ValueError(
                f"Refiner has {parameters:,} parameters; configured budget is "
                f"{min(max_parameters, 249_999):,}"
            )

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, a=math.sqrt(5), nonlinearity="leaky_relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, image: torch.Tensor, propagated: torch.Tensor) -> torch.Tensor:
        """Return refined logits with an explicit residual from propagated probabilities."""
        if image.ndim != 4 or image.shape[1] != 1:
            raise ValueError("image must have shape [B, 1, H, W]")
        if image.shape != propagated.shape:
            raise ValueError("image and propagated tensors must have matching [B, 1, H, W] shapes")
        clipped = propagated.clamp(1e-4, 1.0 - 1e-4)
        prior_logits = torch.logit(clipped)
        features = self.blocks(self.stem(torch.cat((image, clipped), dim=1)))
        result: torch.Tensor = prior_logits + self.output(features)
        return result


MaskRefinementNet = MaskRefiner
