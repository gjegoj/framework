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


def test_focal_loss_supports_4d_multiclass_binary_and_multilabel_modes() -> None:
    logits_4d = torch.randn(2, 3, 4, 4, requires_grad=True)
    mask_3d = torch.randint(0, 3, (2, 4, 4))
    mask_3d[0, 0, 0] = 255
    loss_4d = FocalLoss(gamma=0.0, ignore_index=255)(logits_4d, mask_3d)
    assert torch.isclose(loss_4d, nn.CrossEntropyLoss(ignore_index=255)(logits_4d, mask_3d))

    bin_logits = torch.tensor([[1.2], [-0.5], [2.0]], requires_grad=True)
    bin_targets = torch.tensor([1, 0, 255])
    bin_loss = FocalLoss(gamma=0.0, ignore_index=255, mode="binary")(bin_logits, bin_targets)
    assert torch.isclose(bin_loss, nn.BCEWithLogitsLoss()(bin_logits[:2], torch.tensor([[1.0], [0.0]])))

    # Binary alpha scalar weights positives by alpha and negatives by 1 - alpha.
    weighted_bin = FocalLoss(gamma=0.0, alpha=0.25, mode="binary")(bin_logits[:2], torch.tensor([1, 0]))
    per_elem = nn.functional.binary_cross_entropy_with_logits(
        bin_logits[:2], torch.tensor([[1.0], [0.0]]), reduction="none"
    )
    assert torch.isclose(weighted_bin, (per_elem * torch.tensor([[0.25], [0.75]])).mean())

    # Multilabel mode uses sigmoid per label, so all-zero target [0, 0, 0] yields nonzero loss and gradients.
    ml_logits = torch.tensor([[2.0, -1.0, 0.5]], requires_grad=True)
    ml_targets = torch.tensor([[0.0, 0.0, 0.0]])
    ml_loss = FocalLoss(gamma=2.0, mode="multilabel")(ml_logits, ml_targets)
    assert ml_loss.item() > 0.0
    ml_loss.backward()
    assert ml_logits.grad is not None
    assert (ml_logits.grad > 0.0).all()

    # Fractional gamma (0 < gamma < 1) on saturated logits must keep finite gradients (no 0 * inf = NaN).
    sat_logits = torch.tensor([[20.0]], requires_grad=True)
    sat_loss = FocalLoss(gamma=0.5, mode="binary")(sat_logits, torch.tensor([1]))
    assert torch.isfinite(sat_loss)
    sat_loss.backward()
    assert sat_logits.grad is not None
    assert torch.isfinite(sat_logits.grad).all()

    # Rejects mismatched alpha form and unknown mode at construction time.
    with pytest.raises(ConfigError, match="scalar alpha"):
        FocalLoss(alpha=[0.2, 0.8], mode="binary")
    with pytest.raises(ConfigError, match="per-class alpha"):
        FocalLoss(alpha=0.25, mode="multiclass")
    with pytest.raises(ConfigError, match="mode"):
        FocalLoss(mode="unknown")  # type: ignore[arg-type]
