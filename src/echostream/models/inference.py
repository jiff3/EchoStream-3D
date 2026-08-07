"""Standalone checkpoint loading and deterministic/MC-dropout inference APIs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, cast

import numpy as np
import torch
from torch import nn

from echostream.config import EchoStreamConfig
from echostream.models.refinement import MaskRefinementNet
from echostream.models.segmentation import (
    CompactUNet,
    SegmentationModelType,
    build_segmentation_model,
    prepare_model_input,
)
from echostream.reproducibility import select_device


@dataclass(frozen=True)
class PredictionOutput:
    """Segmentation outputs and execution metadata for one predictor call."""

    logits: np.ndarray
    probabilities: np.ndarray
    masks: np.ndarray
    latency_ms: float
    device: str
    model_type: str
    mc_samples: int


@dataclass(frozen=True)
class RefinementPredictionOutput:
    """Refinement logits, probabilities, mask, latency, and execution device."""

    logits: np.ndarray
    probabilities: np.ndarray
    masks: np.ndarray
    latency_ms: float
    device: str


class SegmentationPredictor:
    """Load a run checkpoint and perform normalization-checked local inference."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: str | torch.device | None = None,
        *,
        threshold: float = 0.5,
    ) -> None:
        """Reconstruct the checkpoint architecture and restore trained weights."""
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be in [0, 1]")
        self.checkpoint_path = Path(checkpoint_path).expanduser().resolve()
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint does not exist: {self.checkpoint_path}")
        self.device = (
            select_device()
            if device is None
            else torch.device(device)
            if isinstance(device, str)
            else device
        )
        checkpoint = cast(
            dict[str, Any],
            torch.load(
                self.checkpoint_path,
                map_location="cpu",
                weights_only=False,
            ),
        )
        self.model_type = cast(SegmentationModelType, checkpoint["model_type"])
        parameters = cast(dict[str, Any], checkpoint["model_parameters"])
        self.window_size = int(parameters["window_size"])
        self.num_classes = int(parameters["num_classes"])
        self.model = build_segmentation_model(
            self.model_type,
            window_size=self.window_size,
            base_channels=int(parameters["base_channels"]),
            dropout=float(parameters["dropout"]),
            num_classes=self.num_classes,
            max_parameters=int(parameters["max_parameters"]),
        )
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.to(self.device).eval()
        mapping = checkpoint.get("class_mapping", {})
        self.class_mapping = {int(key): str(value) for key, value in mapping.items()}
        self.threshold = threshold
        self.random_seed = int(checkpoint.get("random_seed", 0))

    @staticmethod
    def _input_tensor(values: np.ndarray | torch.Tensor) -> torch.Tensor:
        if isinstance(values, np.ndarray):
            tensor = torch.from_numpy(np.asarray(values, dtype=np.float32))
        else:
            tensor = values.detach().to(dtype=torch.float32)
        if tensor.ndim == 2:
            tensor = tensor[None, None]
        elif tensor.ndim == 3:
            tensor = tensor[None]
        elif tensor.ndim != 4:
            raise ValueError("Input must have shape [H,W], [C,H,W], or [B,C,H,W]")
        if not torch.isfinite(tensor).all():
            raise ValueError("Input contains nonfinite values")
        minimum, maximum = float(tensor.min()), float(tensor.max())
        if minimum < -1e-3 or maximum > 1.0 + 1e-3:
            raise ValueError(
                f"Expected normalized input in [0, 1], observed [{minimum:.4f}, {maximum:.4f}]"
            )
        return tensor.clamp(0.0, 1.0)

    @staticmethod
    def _set_dropout(model: nn.Module, enabled: bool) -> None:
        model.eval()
        if enabled:
            for module in model.modules():
                if isinstance(module, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
                    module.train()

    def predict(
        self,
        values: np.ndarray | torch.Tensor,
        *,
        threshold: float | None = None,
        mc_samples: int = 1,
        seed: int | None = None,
    ) -> PredictionOutput:
        """Return logits, probabilities, masks, latency, and execution metadata."""
        if mc_samples < 1:
            raise ValueError("mc_samples must be positive")
        selected_threshold = self.threshold if threshold is None else threshold
        if not 0.0 <= selected_threshold <= 1.0:
            raise ValueError("threshold must be in [0, 1]")
        inputs = prepare_model_input(
            self._input_tensor(values),
            self.model_type,
            self.window_size,
        ).to(self.device)
        if seed is not None:
            torch.manual_seed(seed)
            if self.device.type == "cuda":
                torch.cuda.manual_seed_all(seed)
        self._set_dropout(self.model, mc_samples > 1)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        start = perf_counter()
        logits_samples: list[torch.Tensor] = []
        probability_samples: list[torch.Tensor] = []
        with torch.inference_mode():
            for _ in range(mc_samples):
                logits = self.model(inputs)
                probability = (
                    torch.sigmoid(logits) if self.num_classes == 1 else torch.softmax(logits, dim=1)
                )
                logits_samples.append(logits)
                probability_samples.append(probability)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (perf_counter() - start) * 1000.0
        self.model.eval()
        mean_logits = torch.stack(logits_samples).mean(dim=0)
        mean_probability = torch.stack(probability_samples).mean(dim=0)
        if self.num_classes == 1:
            masks = (mean_probability >= selected_threshold).to(torch.uint8)
        else:
            masks = torch.argmax(mean_probability, dim=1, keepdim=True).to(torch.uint8)
        return PredictionOutput(
            logits=mean_logits.cpu().numpy().astype(np.float32),
            probabilities=mean_probability.cpu().numpy().astype(np.float32),
            masks=masks.cpu().numpy(),
            latency_ms=latency_ms,
            device=str(self.device),
            model_type=self.model_type,
            mc_samples=mc_samples,
        )


class RefinementPredictor:
    """Load a refiner checkpoint without importing training and predict mask corrections."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: str | torch.device | None = None,
        *,
        threshold: float = 0.5,
    ) -> None:
        """Reconstruct and restore a locally trained residual mask refiner."""
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be in [0, 1]")
        self.checkpoint_path = Path(checkpoint_path).expanduser().resolve()
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"Refiner checkpoint does not exist: {self.checkpoint_path}")
        self.device = (
            select_device()
            if device is None
            else torch.device(device)
            if isinstance(device, str)
            else device
        )
        checkpoint = cast(
            dict[str, Any],
            torch.load(self.checkpoint_path, map_location="cpu", weights_only=False),
        )
        if checkpoint.get("model_type") != "mask_refiner":
            raise ValueError("Checkpoint model_type is not mask_refiner")
        parameters = cast(dict[str, Any], checkpoint["model_parameters"])
        self.model = MaskRefinementNet(
            channels=int(parameters["channels"]),
            depth=int(parameters["depth"]),
            dropout=float(parameters["dropout"]),
            max_parameters=int(parameters["max_parameters"]),
        )
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.to(self.device).eval()
        self.threshold = threshold

    @staticmethod
    def _single_channel(values: np.ndarray | torch.Tensor, name: str) -> torch.Tensor:
        tensor = (
            torch.from_numpy(np.asarray(values, dtype=np.float32))
            if isinstance(values, np.ndarray)
            else values.detach().to(dtype=torch.float32)
        )
        if tensor.ndim == 2:
            tensor = tensor[None, None]
        elif tensor.ndim == 3:
            tensor = tensor[None]
        if tensor.ndim != 4 or tensor.shape[1] != 1:
            raise ValueError(f"{name} must have shape [H,W], [1,H,W], or [B,1,H,W]")
        if not torch.isfinite(tensor).all():
            raise ValueError(f"{name} contains nonfinite values")
        if float(tensor.min()) < -1e-3 or float(tensor.max()) > 1.0 + 1e-3:
            raise ValueError(f"{name} must be normalized to [0, 1]")
        return tensor.clamp(0.0, 1.0)

    def predict(
        self,
        image: np.ndarray | torch.Tensor,
        propagated_probability: np.ndarray | torch.Tensor,
        *,
        threshold: float | None = None,
    ) -> RefinementPredictionOutput:
        """Refine one or more propagated probabilities under inference mode."""
        selected_threshold = self.threshold if threshold is None else threshold
        if not 0.0 <= selected_threshold <= 1.0:
            raise ValueError("threshold must be in [0, 1]")
        image_tensor = self._single_channel(image, "image").to(self.device)
        propagated_tensor = self._single_channel(
            propagated_probability, "propagated_probability"
        ).to(self.device)
        if image_tensor.shape != propagated_tensor.shape:
            raise ValueError("image and propagated_probability shapes must match")
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        start = perf_counter()
        with torch.inference_mode():
            logits = self.model(image_tensor, propagated_tensor)
            probabilities = torch.sigmoid(logits)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (perf_counter() - start) * 1000.0
        masks = probabilities >= selected_threshold
        return RefinementPredictionOutput(
            logits=logits.cpu().numpy().astype(np.float32),
            probabilities=probabilities.cpu().numpy().astype(np.float32),
            masks=masks.cpu().numpy().astype(np.uint8),
            latency_ms=latency_ms,
            device=str(self.device),
        )


def find_latest_checkpoint(
    config: EchoStreamConfig,
    model_types: set[str],
) -> Path | None:
    """Return the newest best checkpoint whose run summary has an accepted model type."""
    runs_dir = config.paths.resolve("artifacts") / "runs"
    checkpoints: list[Path] = []
    if runs_dir.is_dir():
        for summary_path in runs_dir.glob("*/summary.json"):
            try:
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
            except (OSError, ValueError, TypeError):
                continue
            checkpoint = summary_path.parent / "best.pt"
            if summary.get("model_type") in model_types and checkpoint.is_file():
                checkpoints.append(checkpoint)
    return max(checkpoints, key=lambda path: path.stat().st_mtime_ns) if checkpoints else None


def _latest_segmentation_checkpoint(config: EchoStreamConfig) -> Path | None:
    return find_latest_checkpoint(config, {"unet2d", "unet25d"})


def load_stream_models(
    config: EchoStreamConfig,
    device: torch.device,
    checkpoint_path: str | Path | None = None,
    *,
    refiner_checkpoint_path: str | Path | None = None,
) -> tuple[CompactUNet, MaskRefinementNet]:
    """Load segmentation and refinement models without importing training code."""
    selected_checkpoint = (
        Path(checkpoint_path).resolve()
        if checkpoint_path is not None
        else _latest_segmentation_checkpoint(config)
    )
    if selected_checkpoint is None:
        raise FileNotFoundError(
            "No segmentation run checkpoint found beneath artifacts/runs. "
            "Run echostream-train-segmentation first."
        )
    predictor = SegmentationPredictor(selected_checkpoint, device)
    legacy_refiner = config.paths.resolve(config.paths.artifacts) / "refiner.pt"
    refiner_path = (
        Path(refiner_checkpoint_path).expanduser().resolve()
        if refiner_checkpoint_path is not None
        else find_latest_checkpoint(config, {"mask_refiner"})
    )
    if refiner_path is None and legacy_refiner.is_file():
        refiner_path = legacy_refiner
    if refiner_path is None:
        refiner_path = legacy_refiner
    if not refiner_path.is_file():
        raise FileNotFoundError(
            f"Refinement checkpoint does not exist: {refiner_path}. "
            "Run echostream-train-refiner first."
        )
    refiner_checkpoint = cast(
        dict[str, Any],
        torch.load(refiner_path, map_location=device, weights_only=False),
    )
    parameters = cast(dict[str, Any], refiner_checkpoint.get("model_parameters", {}))
    refiner = MaskRefinementNet(
        int(parameters.get("channels", config.refiner.channels)),
        int(parameters.get("depth", config.refiner.depth)),
        float(parameters.get("dropout", config.refiner.dropout)),
        int(parameters.get("max_parameters", config.refiner.max_parameters)),
    )
    refiner.load_state_dict(refiner_checkpoint["model_state"])
    return predictor.model, refiner
