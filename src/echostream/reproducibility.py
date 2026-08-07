"""Deterministic seeding and hardware-device selection helpers."""

from __future__ import annotations

import os
import random
from collections.abc import Callable

import numpy as np
import torch


def seed_everything(seed: int, deterministic_algorithms: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch, including all visible accelerators."""
    if seed < 0:
        raise ValueError("seed must be non-negative")
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(deterministic_algorithms, warn_only=True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = deterministic_algorithms


def make_worker_init_fn(base_seed: int) -> Callable[[int], None]:
    """Create a deterministic DataLoader worker initializer."""

    def _seed_worker(worker_id: int) -> None:
        worker_seed = (base_seed + worker_id) % (2**32)
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)

    return _seed_worker


def make_torch_generator(seed: int) -> torch.Generator:
    """Return a manually seeded CPU generator suitable for a DataLoader."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def select_device(enable_cuda: bool = True, enable_mps: bool = True) -> torch.device:
    """Select CUDA, then Apple MPS, then CPU according to availability and policy."""
    if enable_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    mps_backend = getattr(torch.backends, "mps", None)
    if enable_mps and mps_backend is not None and mps_backend.is_available():
        return torch.device("mps")
    return torch.device("cpu")
