"""Unit tests for BinaryCrossEntropyLoss alignment, ignore_index, and MixUp soft targets."""

import pytest
import torch
from torch import nn

from mlfw.core import ConfigError, DataError
from mlfw.losses import BinaryCrossEntropyLoss


def test_bce_matches_torch_on_1d_and_spatial_targets() -> None:
    logits_2d = torch.tensor([[1.2], [-0.4], [0.7]])
    targets_1d = torch.tensor([1, 0, 1])
    assert torch.isclose(
        BinaryCrossEntropyLoss()(logits_2d, targets_1d),
        nn.BCEWithLogitsLoss()(logits_2d, targets_1d.unsqueeze(1).float()),
    )

    logits_4d = torch.randn(2, 1, 4, 4)
    masks_3d = torch.randint(0, 2, (2, 4, 4))
    assert torch.isclose(
        BinaryCrossEntropyLoss(pos_weight=2.0)(logits_4d, masks_3d),
        nn.BCEWithLogitsLoss(pos_weight=torch.tensor([2.0]).view(1, 1, 1, 1))(logits_4d, masks_3d.unsqueeze(1).float()),
    )


def test_bce_excludes_ignore_index_and_handles_all_ignored() -> None:
    logits = torch.tensor([[2.0], [-1.0], [5.0]], requires_grad=True)
    targets = torch.tensor([1, 0, 255])

    loss = BinaryCrossEntropyLoss(ignore_index=255)(logits, targets)
    expected = nn.BCEWithLogitsLoss()(logits[:2], torch.tensor([[1.0], [0.0]]))
    assert torch.isclose(loss, expected)

    all_ignored = BinaryCrossEntropyLoss(ignore_index=255)(logits, torch.tensor([255, 255, 255]))
    assert torch.isfinite(all_ignored)
    assert all_ignored.item() == 0.0
    all_ignored.backward()


def test_bce_handles_two_column_mixup_soft_targets_and_zeroed_ignore_rows() -> None:
    logits = torch.tensor([[1.0], [-0.5], [2.0]], requires_grad=True)
    # Row 2 was zeroed by MixUp because it touched ignore_index.
    soft = torch.tensor([[0.2, 0.8], [0.7, 0.3], [0.0, 0.0]])

    loss = BinaryCrossEntropyLoss(ignore_index=-100)(logits, soft)
    expected = nn.BCEWithLogitsLoss()(logits[:2], torch.tensor([[0.8], [0.3]]))
    assert torch.isclose(loss, expected)

    loss.backward()
    assert logits.grad is not None
    assert logits.grad[2].item() == 0.0


def test_bce_rejects_invalid_config_and_mismatched_shapes() -> None:
    with pytest.raises(ConfigError, match="pos_weight"):
        BinaryCrossEntropyLoss(pos_weight=0.0)
    with pytest.raises(ConfigError, match="ignore_index"):
        BinaryCrossEntropyLoss(ignore_index=True)
    with pytest.raises(DataError, match="incompatible"):
        BinaryCrossEntropyLoss()(torch.zeros(2, 3), torch.zeros(2))
