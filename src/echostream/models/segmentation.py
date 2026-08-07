"""Compact four-level 2D and 2.5D U-Net segmentation architectures."""

from __future__ import annotations

from typing import Literal

import torch
from torch import nn
from torch.nn import functional as F

SegmentationModelType = Literal["unet2d", "unet25d"]


def _group_count(channels: int) -> int:
    for groups in range(min(8, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class ConvBlock(nn.Module):
    """Two Kaiming-initialized convolutions with group normalization and SiLU."""

    def __init__(self, input_channels: int, output_channels: int, dropout: float) -> None:
        """Construct one spatial-dropout convolution block."""
        super().__init__()
        groups = _group_count(output_channels)
        self.layers = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, output_channels),
            nn.SiLU(inplace=True),
            nn.Dropout2d(dropout),
            nn.Conv2d(output_channels, output_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, output_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Apply normalized convolutions to one resolution level."""
        result: torch.Tensor = self.layers(inputs)
        return result


class CompactUNet(nn.Module):
    """Four-level U-Net shared by independent 2D and adjacent-slice models."""

    def __init__(
        self,
        input_channels: int,
        base_channels: int = 16,
        dropout: float = 0.1,
        num_classes: int = 1,
        max_parameters: int = 5_000_000,
    ) -> None:
        """Build, initialize, and enforce the configured parameter budget."""
        super().__init__()
        if input_channels < 1 or base_channels < 4 or num_classes < 1:
            raise ValueError("input channels, classes, and a base width of at least 4 are required")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        channels = (
            base_channels,
            base_channels * 2,
            base_channels * 4,
            base_channels * 8,
        )
        bottleneck_channels = min(base_channels * 16, 256)
        self.input_channels = input_channels
        self.num_classes = num_classes
        self.encoder1 = ConvBlock(input_channels, channels[0], dropout)
        self.encoder2 = ConvBlock(channels[0], channels[1], dropout)
        self.encoder3 = ConvBlock(channels[1], channels[2], dropout)
        self.encoder4 = ConvBlock(channels[2], channels[3], dropout)
        self.bottleneck = ConvBlock(channels[3], bottleneck_channels, dropout)
        self.decoder4 = ConvBlock(bottleneck_channels + channels[3], channels[3], dropout)
        self.decoder3 = ConvBlock(channels[3] + channels[2], channels[2], dropout)
        self.decoder2 = ConvBlock(channels[2] + channels[1], channels[1], dropout)
        self.decoder1 = ConvBlock(channels[1] + channels[0], channels[0], dropout)
        self.output = nn.Conv2d(channels[0], num_classes, 1)
        self.apply(initialize_kaiming)
        parameters = count_trainable_parameters(self)
        if parameters > max_parameters:
            raise ValueError(
                f"Segmentation model has {parameters:,} trainable parameters; "
                f"configured limit is {max_parameters:,}"
            )

    @staticmethod
    def _upsample(inputs: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        return F.interpolate(
            inputs,
            size=skip.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return `[B, C, H, W]` segmentation logits."""
        if inputs.ndim != 4 or inputs.shape[1] != self.input_channels:
            raise ValueError(
                f"Expected [B, {self.input_channels}, H, W], got {tuple(inputs.shape)}"
            )
        if min(inputs.shape[-2:]) < 16:
            raise ValueError("Input height and width must each be at least 16")
        level1 = self.encoder1(inputs)
        level2 = self.encoder2(F.max_pool2d(level1, 2))
        level3 = self.encoder3(F.max_pool2d(level2, 2))
        level4 = self.encoder4(F.max_pool2d(level3, 2))
        bottleneck = self.bottleneck(F.max_pool2d(level4, 2))
        decoded4 = self.decoder4(torch.cat((self._upsample(bottleneck, level4), level4), dim=1))
        decoded3 = self.decoder3(torch.cat((self._upsample(decoded4, level3), level3), dim=1))
        decoded2 = self.decoder2(torch.cat((self._upsample(decoded3, level2), level2), dim=1))
        decoded1 = self.decoder1(torch.cat((self._upsample(decoded2, level1), level1), dim=1))
        result: torch.Tensor = self.output(decoded1)
        return result


class IndependentUNet2D(CompactUNet):
    """Independent center-slice baseline with one input channel."""

    def __init__(
        self,
        base_channels: int = 16,
        dropout: float = 0.1,
        num_classes: int = 1,
        max_parameters: int = 5_000_000,
    ) -> None:
        """Construct the one-channel baseline U-Net."""
        super().__init__(1, base_channels, dropout, num_classes, max_parameters)


class UNet2D(IndependentUNet2D):
    """Public independent 2D baseline architecture."""


class UNet25D(CompactUNet):
    """Adjacent-slice U-Net treating an odd slice window as input channels."""

    def __init__(
        self,
        window_size: int = 5,
        base_channels: int = 16,
        dropout: float = 0.1,
        num_classes: int = 1,
        max_parameters: int = 5_000_000,
    ) -> None:
        """Construct the multi-slice model for an odd context window."""
        if window_size < 1 or window_size % 2 == 0:
            raise ValueError("window_size must be a positive odd integer")
        super().__init__(window_size, base_channels, dropout, num_classes, max_parameters)
        self.window_size = window_size


class TinyUNet25D(UNet25D):
    """Backward-compatible name for the four-level lightweight 2.5D U-Net."""


def initialize_kaiming(module: nn.Module) -> None:
    """Apply Kaiming initialization to convolutions and identity group norms."""
    if isinstance(module, nn.Conv2d):
        nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.GroupNorm):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)


def build_segmentation_model(
    model_type: SegmentationModelType,
    *,
    window_size: int,
    base_channels: int,
    dropout: float,
    num_classes: int,
    max_parameters: int,
) -> CompactUNet:
    """Construct a configured independent 2D or adjacent-slice U-Net."""
    if model_type == "unet2d":
        return UNet2D(
            base_channels,
            dropout,
            num_classes,
            max_parameters,
        )
    if model_type == "unet25d":
        return UNet25D(
            window_size,
            base_channels,
            dropout,
            num_classes,
            max_parameters,
        )
    raise ValueError(f"Unsupported segmentation model type: {model_type}")


def prepare_model_input(
    inputs: torch.Tensor,
    model_type: SegmentationModelType,
    window_size: int,
) -> torch.Tensor:
    """Select the center channel for 2D or validate the full 2.5D window."""
    if inputs.ndim != 4:
        raise ValueError(f"Expected a 4D input tensor, got {tuple(inputs.shape)}")
    if model_type == "unet2d":
        if inputs.shape[1] == 1:
            return inputs
        return inputs[:, inputs.shape[1] // 2 : inputs.shape[1] // 2 + 1]
    if inputs.shape[1] != window_size:
        raise ValueError(f"unet25d expects {window_size} channels, got {inputs.shape[1]}")
    return inputs


def count_trainable_parameters(model: nn.Module) -> int:
    """Count trainable scalar parameters in a PyTorch module."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
