"""Unit tests for RankNetLoss pairwise logistic ranking objective."""

from __future__ import annotations

import math

import pytest
import torch

from mlfw.core import ConfigError, DataError
from mlfw.losses import MarginRankingLoss, RankNetLoss, loss_registry


def test_ranknet_loss_is_registered_and_stateless() -> None:
    assert loss_registry.get("ranknet") is RankNetLoss
    loss_fn = RankNetLoss()
    assert loss_fn.state_dict() == {}
    assert list(loss_fn.parameters()) == []


@pytest.mark.parametrize(
    ("first", "second", "target", "expected"),
    [
        ([2.0], [1.0], [1.0], math.log(1.0 + math.exp(-1.0))),
        ([2.0], [1.0], [0.0], 1.0 + math.log(1.0 + math.exp(-1.0))),
        ([2.0], [1.0], [0.75], 0.25 + math.log(1.0 + math.exp(-1.0))),
        ([1.5], [1.5], [0.5], math.log(2.0)),
    ],
)
def test_ranknet_loss_matches_exact_values(
    first: list[float],
    second: list[float],
    target: list[float],
    expected: float,
) -> None:
    loss_fn = RankNetLoss()
    value = loss_fn(torch.stack((torch.tensor(first), torch.tensor(second)), dim=1), torch.tensor(target))

    assert value.ndim == 0 and value.dtype is torch.float32
    assert value.item() == pytest.approx(expected, rel=1e-6)


def test_ranknet_loss_avoids_fp16_subtraction_overflow_and_preserves_gradients() -> None:
    first = torch.tensor([60000.0], dtype=torch.float16, requires_grad=True)
    second = torch.tensor([-60000.0], dtype=torch.float16, requires_grad=True)
    # Lower score (-60000) is preferred -> target=0.0, softplus(120000) == 120000.
    target = torch.tensor([0.0], dtype=torch.float16)

    scores = torch.stack((first, second), dim=1)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        loss = RankNetLoss()(scores, target)

    assert loss.ndim == 0 and loss.dtype is torch.float32
    assert torch.isfinite(loss)
    assert loss.item() == pytest.approx(120000.0, rel=1e-5)

    loss.backward()
    assert first.grad is not None and second.grad is not None
    assert torch.isfinite(first.grad).all() and torch.isfinite(second.grad).all()
    assert first.grad.item() == pytest.approx(1.0, abs=1e-3)
    assert second.grad.item() == pytest.approx(-1.0, abs=1e-3)


@pytest.mark.parametrize("target", [torch.tensor([1]), torch.tensor([[1.0]])])
def test_ranknet_hard_or_probability_column(target: torch.Tensor) -> None:
    assert RankNetLoss()(torch.tensor([[2.0, 1.0]]), target).item() == pytest.approx(math.log1p(math.exp(-1)))


@pytest.mark.parametrize(
    ("scores", "target", "match"),
    [
        (torch.randn(2, 1, 2), torch.ones(2), "scores"),
        (torch.randn(2, 3), torch.ones(2), "scores"),
        (torch.empty(0, 2), torch.empty(0), "at least 1 pair"),
        (torch.ones(2, 2, dtype=torch.long), torch.ones(2), "floating-point"),
        (torch.ones(2, 2), torch.ones(2, dtype=torch.int32), "int64"),
        (torch.ones(2, 2), torch.ones(2, 1, dtype=torch.int64), "int64"),
        (torch.ones(2, 2), torch.ones(3), "shape"),
        (torch.ones(2, 2), torch.ones(2, device="meta"), "device"),
        (torch.ones(2, 2), None, "target"),
    ],
)
def test_ranknet_loss_rejects_invalid_inputs_with_data_error(
    scores: torch.Tensor, target: torch.Tensor | None, match: str
) -> None:
    with pytest.raises(DataError, match=match):
        RankNetLoss()(scores, target)


def test_margin_ranking_converts_preferences_and_subtracts_in_fp32() -> None:
    scores = torch.tensor([[60000.0, -60000.0], [1.0, 2.0]], dtype=torch.float16, requires_grad=True)
    assert loss_registry.get("margin_ranking") is MarginRankingLoss
    criterion = MarginRankingLoss(margin=1.0)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        loss = criterion(scores, torch.tensor([0, 1]))
    assert loss.dtype == torch.float32
    assert loss.item() == 60001.5
    loss.backward()
    torch.testing.assert_close(scores.grad, scores.new_tensor([[0.5, -0.5], [-0.5, 0.5]]))


@pytest.mark.parametrize("margin", [-0.5, float("nan"), float("inf"), True])
def test_margin_ranking_rejects_invalid_margin(margin: float) -> None:
    with pytest.raises(ConfigError, match="margin"):
        MarginRankingLoss(margin=margin)


@pytest.mark.parametrize("target", [None, torch.tensor([1.0]), torch.tensor([[1]]), torch.tensor([1, 0])])
def test_margin_ranking_requires_one_hard_index_per_pair(target: torch.Tensor | None) -> None:
    with pytest.raises(DataError, match="int64"):
        MarginRankingLoss()(torch.tensor([[3.0, 2.0]]), target)
