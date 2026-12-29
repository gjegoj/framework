"""Unit tests for CrossEntropyLoss parity, mixed precision, and edge cases."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F  # noqa: N812

from mlfw.losses import CrossEntropyLoss


@pytest.mark.parametrize("use_weight", [False, True])
@pytest.mark.parametrize("label_smoothing", [0.0, 0.1])
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_cross_entropy_hard_targets_match_torch_and_gradients(
    use_weight: bool, label_smoothing: float, reduction: str
) -> None:
    torch.manual_seed(0)
    weight = torch.tensor([0.5, 1.5, 2.0]) if use_weight else None
    logits_cand = torch.randn(5, 3, requires_grad=True)
    logits_ref = logits_cand.detach().clone().requires_grad_(True)
    targets = torch.tensor([0, -100, 2, 1, -100])

    cand = CrossEntropyLoss(weight=weight, ignore_index=-100, reduction=reduction, label_smoothing=label_smoothing)(
        logits_cand, targets
    )
    ref = F.cross_entropy(
        logits_ref, targets, weight=weight, ignore_index=-100, reduction=reduction, label_smoothing=label_smoothing
    )
    torch.testing.assert_close(cand, ref)

    cand.sum().backward()
    ref.sum().backward()
    assert logits_cand.grad is not None and logits_ref.grad is not None
    torch.testing.assert_close(logits_cand.grad, logits_ref.grad)
    assert torch.equal(logits_cand.grad[[1, 4]], torch.zeros(2, 3))


@pytest.mark.parametrize("use_weight", [False, True])
@pytest.mark.parametrize("label_smoothing", [0.0, 0.1])
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_cross_entropy_soft_targets_match_filtered_torch_and_zero_ignored_rows(
    use_weight: bool, label_smoothing: float, reduction: str
) -> None:
    torch.manual_seed(1)
    weight = torch.tensor([0.5, 1.5, 2.0]) if use_weight else None
    logits_cand = torch.randn(4, 3, requires_grad=True)
    logits_ref = logits_cand.detach().clone().requires_grad_(True)
    # Rows 1 and 3 are zeroed ignore rows from MixUp/CutMix.
    soft = torch.tensor([[0.7, 0.3, 0.0], [0.0, 0.0, 0.0], [0.2, 0.5, 0.3], [0.0, 0.0, 0.0]])
    valid = soft.sum(dim=1) > 0.0

    cand = CrossEntropyLoss(weight=weight, ignore_index=255, reduction=reduction, label_smoothing=label_smoothing)(
        logits_cand, soft
    )
    if reduction == "none":
        ref = torch.zeros(4)
        ref[valid] = F.cross_entropy(
            logits_ref[valid], soft[valid], weight=weight, reduction="none", label_smoothing=label_smoothing
        )
    else:
        ref = F.cross_entropy(
            logits_ref[valid], soft[valid], weight=weight, reduction=reduction, label_smoothing=label_smoothing
        )
    torch.testing.assert_close(cand, ref)

    cand.sum().backward()
    ref.sum().backward()
    assert logits_cand.grad is not None and logits_ref.grad is not None
    torch.testing.assert_close(logits_cand.grad, logits_ref.grad)
    assert torch.equal(logits_cand.grad[[1, 3]], torch.zeros(2, 3))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("soft", [False, True])
def test_cross_entropy_all_ignored_returns_zero_with_zero_finite_grads(dtype: torch.dtype, soft: bool) -> None:
    logits = torch.randn(4, 3, dtype=dtype, requires_grad=True)
    targets = torch.zeros(4, 3, dtype=dtype) if soft else torch.full((4,), 255, dtype=torch.long)
    loss_fn = CrossEntropyLoss(ignore_index=255, label_smoothing=0.1)

    with torch.autocast(device_type="cpu", dtype=dtype, enabled=dtype != torch.float32):
        loss = loss_fn(logits, targets)
    assert torch.isfinite(loss)
    assert loss.item() == 0.0
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert torch.equal(logits.grad, torch.zeros_like(logits))


def test_cross_entropy_handles_uint8_targets_with_weights() -> None:
    logits = torch.tensor([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0], [0.5, 1.5, -0.5]], requires_grad=True)
    weight = torch.tensor([0.5, 1.5, 2.0])
    targets = torch.tensor([0, 2, 1], dtype=torch.uint8)

    loss = CrossEntropyLoss(weight=weight)(logits, targets)
    expected = F.cross_entropy(logits, targets.long(), weight=weight)
    torch.testing.assert_close(loss, expected)


@pytest.mark.parametrize("batch_size", [1, 8])
def test_cross_entropy_zero_effective_weight_returns_zero_independent_of_batch_size(batch_size: int) -> None:
    logits = torch.zeros(batch_size, 3, requires_grad=True)
    targets = torch.zeros(batch_size, dtype=torch.long)
    weight = torch.tensor([0.0, 1.0, 1.0])

    loss = CrossEntropyLoss(weight=weight, label_smoothing=0.1)(logits, targets)
    assert loss.item() == 0.0
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert torch.equal(logits.grad, torch.zeros_like(logits))
