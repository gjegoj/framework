"""Unit tests for FocalLoss hard/soft target equivalence and numerical edge cases."""

import pytest
import torch
from torch import nn

from mlfw.core import ConfigError
from mlfw.losses import FocalLoss


def test_focal_loss_gamma_zero_matches_cross_entropy_on_hard_targets() -> None:
    logits = torch.tensor([[1.5, -0.5, 0.2], [-0.3, 2.1, 0.1]])
    targets = torch.tensor([0, 1])

    assert torch.isclose(FocalLoss(gamma=0.0)(logits, targets), nn.CrossEntropyLoss()(logits, targets))


def test_focal_loss_is_continuous_between_hard_and_one_hot_targets() -> None:
    logits = torch.tensor([[1.5, -0.5, 0.2], [-0.3, 2.1, 0.1]])
    weights = [1.0, 2.0, 0.5]
    hard_targets = torch.tensor([0, 1])
    one_hot = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

    assert torch.isclose(
        FocalLoss(gamma=0.0, alpha=weights)(logits, hard_targets),
        FocalLoss(gamma=0.0, alpha=weights)(logits, one_hot),
    )


def test_focal_loss_gamma_zero_matches_weighted_cross_entropy_on_soft_targets() -> None:
    logits = torch.tensor([[1.5, -0.5, 0.2], [-0.3, 2.1, 0.1]])
    weights = [1.0, 2.0, 0.5]
    soft_targets = torch.tensor([[0.8, 0.2, 0.0], [0.1, 0.7, 0.2]])
    ce_weighted = nn.CrossEntropyLoss(weight=torch.tensor(weights))

    assert torch.isclose(FocalLoss(gamma=0.0, alpha=weights)(logits, soft_targets), ce_weighted(logits, soft_targets))


def test_focal_loss_handles_all_ignored_targets_without_nan() -> None:
    logits = torch.tensor([[1.0, 0.5], [0.2, -0.4]], requires_grad=True)
    targets = torch.tensor([-100, -100])

    loss = FocalLoss(ignore_index=-100)(logits, targets)
    assert torch.isfinite(loss)
    assert loss.item() == 0.0
    loss.backward()


@pytest.mark.parametrize("bad_gamma", [-1.0, -0.01])
def test_focal_loss_rejects_negative_gamma(bad_gamma: float) -> None:
    with pytest.raises(ConfigError, match=r"gamma must be >= 0\.0"):
        FocalLoss(gamma=bad_gamma)
