"""Random seeding and device fallback tests."""

import numpy as np
import torch

from echostream.reproducibility import seed_everything, select_device


def test_repeated_seeding_repeats_numpy_and_torch() -> None:
    """Resetting one seed reproduces both NumPy and PyTorch draws."""
    seed_everything(17)
    first_numpy = np.random.random(4)
    first_torch = torch.rand(4)
    seed_everything(17)
    assert np.array_equal(first_numpy, np.random.random(4))
    assert torch.equal(first_torch, torch.rand(4))


def test_disabled_accelerators_select_cpu() -> None:
    """Device policy always provides an explicit CPU fallback."""
    assert select_device(enable_cuda=False, enable_mps=False).type == "cpu"
