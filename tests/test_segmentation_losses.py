"""Binary, multiclass, empty-mask, and optimizer-step loss tests."""

import torch

from echostream.models.segmentation import IndependentUNet2D
from echostream.training.losses import (
    dice_bce_loss,
    multiclass_segmentation_loss,
    multiclass_soft_dice_loss,
)


def test_binary_loss_is_finite_and_weighted() -> None:
    """Binary BCE-Dice loss is finite and differentiable."""
    logits = torch.zeros(2, 1, 16, 16, requires_grad=True)
    target = torch.zeros_like(logits)
    target[:, :, 4:10, 5:12] = 1
    loss = dice_bce_loss(logits, target)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None


def test_multiclass_losses_support_integer_targets() -> None:
    """Cross-entropy plus multiclass Dice accepts `[B,1,H,W]` class labels."""
    logits = torch.randn(2, 3, 12, 12, requires_grad=True)
    target = torch.randint(0, 3, (2, 1, 12, 12))
    dice_loss = multiclass_soft_dice_loss(logits, target)
    total = multiclass_segmentation_loss(logits, target)
    assert torch.isfinite(dice_loss)
    assert torch.isfinite(total)
    total.backward()


def test_empty_masks_do_not_produce_nan() -> None:
    """Binary and multiclass empty-foreground batches remain numerically safe."""
    binary = dice_bce_loss(torch.full((2, 1, 8, 8), -20.0), torch.zeros(2, 1, 8, 8))
    multiclass = multiclass_segmentation_loss(
        torch.zeros(2, 3, 8, 8),
        torch.zeros(2, 1, 8, 8, dtype=torch.long),
    )
    assert torch.isfinite(binary)
    assert torch.isfinite(multiclass)


def test_one_optimizer_step_updates_model() -> None:
    """A complete forward, backward, clipping, and AdamW step changes parameters."""
    model = IndependentUNet2D(base_channels=4, dropout=0.0, max_parameters=500_000)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    inputs = torch.rand(1, 1, 32, 32)
    target = (inputs > 0.5).float()
    before = model.output.weight.detach().clone()
    loss = dice_bce_loss(model(inputs), target)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    assert not torch.equal(before, model.output.weight.detach())
