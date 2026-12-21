"""Unit tests for CompositeLoss weighted sum and component reporting."""

import pytest
import torch
from segmentation_models_pytorch.losses import DiceLoss
from torch import nn

from mlfw.core import ConfigError, ModelError
from mlfw.losses import CompositeLoss


def test_composite_loss_computes_weighted_sum_and_unweighted_components() -> None:
    ce = nn.CrossEntropyLoss(ignore_index=255)
    dice = DiceLoss(mode="multiclass", ignore_index=255)
    composite = CompositeLoss(losses={"ce": ce, "dice": dice}, weights={"ce": 0.4, "dice": 0.6})

    logits = torch.randn(2, 3, 4, 4, requires_grad=True)
    mask = torch.randint(0, 3, (2, 4, 4))

    expected_ce = ce(logits, mask)
    expected_dice = dice(logits, mask)
    expected_total = 0.4 * expected_ce + 0.6 * expected_dice

    total, components = composite.forward_with_components(logits, mask)
    assert torch.isclose(total, expected_total)
    assert torch.isclose(composite(logits, mask), expected_total)
    assert set(components) == {"loss_ce", "loss_dice"}
    assert isinstance(components["loss_ce"], torch.Tensor)
    assert not components["loss_ce"].requires_grad
    assert torch.isclose(components["loss_ce"], expected_ce.detach())
    assert torch.isclose(components["loss_dice"], expected_dice.detach())

    total.backward()
    assert logits.grad is not None


def test_composite_loss_reports_the_term_returning_a_python_float() -> None:
    class FloatLoss(nn.Module):
        def forward(self, outputs: torch.Tensor, targets: torch.Tensor) -> float:
            return (outputs - targets).abs().mean().item()

    composite = CompositeLoss({"mse": nn.MSELoss(), "mae": FloatLoss()})
    with pytest.raises(ModelError, match=r"term 'mae'.*scalar \(0D\) tensor, got float"):
        composite(torch.tensor([2.0]), torch.tensor([1.0]))


@pytest.mark.parametrize(
    ("factory", "match"),
    [
        (lambda: CompositeLoss({}), "at least one"),
        (lambda: CompositeLoss({"ce": nn.CrossEntropyLoss()}, weights={"dice": 1.0}), "unknown"),
        (lambda: CompositeLoss({"ce": nn.CrossEntropyLoss()}, weights={"ce": 0.0}), "positive"),
        (lambda: CompositeLoss({"ce": nn.CrossEntropyLoss()}, weights={"ce": -0.5}), "nonnegative"),
        (lambda: CompositeLoss({"a.b": nn.CrossEntropyLoss()}), "invalid or reserved"),
        (lambda: CompositeLoss({"training": nn.CrossEntropyLoss()}), "invalid or reserved"),
    ],
)
def test_composite_loss_rejects_invalid_arguments(factory: object, match: str) -> None:
    assert callable(factory)
    with pytest.raises(ConfigError, match=match):
        factory()


def test_composite_loss_allows_zero_term_weight_with_positive_sibling_and_validates_set_weight() -> None:
    composite = CompositeLoss(
        {"ce": nn.CrossEntropyLoss(), "dice": DiceLoss(mode="multiclass")},
        weights={"ce": 1.0, "dice": 0.0},
    )
    assert composite.weights == {"ce": 1.0, "dice": 0.0}

    composite.set_weight("dice", 0.5)
    assert composite.weights["dice"] == 0.5
    composite.set_weight("dice", 0.0)
    assert composite.weights["dice"] == 0.0

    with pytest.raises(ConfigError, match=r"unknown loss term 'missing'"):
        composite.set_weight("missing", 0.5)
    with pytest.raises(ConfigError, match=r"finite nonnegative"):
        composite.set_weight("dice", -0.1)
