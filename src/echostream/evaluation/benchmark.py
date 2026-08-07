"""Wall-time, throughput, model-size, and resident-memory benchmarking."""

from __future__ import annotations

from time import perf_counter

import psutil
import torch
from torch import nn

from echostream.evaluation.statistics import latency_statistics
from echostream.models.segmentation import count_trainable_parameters


@torch.inference_mode()
def benchmark_model(
    model: nn.Module,
    sample: torch.Tensor,
    device: torch.device,
    warmup_runs: int = 2,
    benchmark_runs: int = 10,
) -> dict[str, float | int | str]:
    """Benchmark repeated local inference without retaining output tensors."""
    if warmup_runs < 0 or benchmark_runs < 1:
        raise ValueError("warmup_runs must be non-negative and benchmark_runs positive")
    model = model.to(device).eval()
    sample = sample.to(device)
    for _ in range(warmup_runs):
        model(sample)
    if device.type == "cuda":
        torch.cuda.synchronize()
    timings: list[float] = []
    process = psutil.Process()
    for _ in range(benchmark_runs):
        start = perf_counter()
        model(sample)
        if device.type == "cuda":
            torch.cuda.synchronize()
        timings.append((perf_counter() - start) * 1000.0)
    parameters = count_trainable_parameters(model)
    statistics = latency_statistics(timings)
    return {
        "device": str(device),
        "parameters": parameters,
        "parameter_size_mb": parameters * 4 / (1024 * 1024),
        **statistics,
        "throughput_frames_per_second": statistics["frames_per_second"],
        "rss_mb": process.memory_info().rss / (1024 * 1024),
    }


@torch.inference_mode()
def benchmark_refinement_model(
    model: nn.Module,
    image: torch.Tensor,
    probability: torch.Tensor,
    device: torch.device,
    warmup_runs: int = 2,
    benchmark_runs: int = 10,
) -> dict[str, float | int | str]:
    """Benchmark a two-input mask-refinement model after untimed warm-up."""
    if warmup_runs < 0 or benchmark_runs < 1:
        raise ValueError("warmup_runs must be non-negative and benchmark_runs positive")
    model = model.to(device).eval()
    image = image.to(device)
    probability = probability.to(device)
    for _ in range(warmup_runs):
        model(image, probability)
    if device.type == "cuda":
        torch.cuda.synchronize()
    timings: list[float] = []
    process = psutil.Process()
    for _ in range(benchmark_runs):
        start = perf_counter()
        model(image, probability)
        if device.type == "cuda":
            torch.cuda.synchronize()
        timings.append((perf_counter() - start) * 1000.0)
    parameters = count_trainable_parameters(model)
    statistics = latency_statistics(timings)
    return {
        "device": str(device),
        "parameters": parameters,
        "parameter_size_mb": parameters * 4 / (1024 * 1024),
        **statistics,
        "rss_mb": process.memory_info().rss / (1024 * 1024),
    }
