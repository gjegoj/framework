"""Unit tests for NT-Xent and symmetric InfoNCE contrastive losses."""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch

from mlfw.core import ConfigError, DataError
from mlfw.losses import InfoNCELoss, NTXentLoss, TripletMarginLoss, loss_registry


def test_contrastive_losses_are_registered() -> None:
    assert loss_registry.get("triplet_margin") is TripletMarginLoss
    assert loss_registry.get("nt_xent") is NTXentLoss
    assert loss_registry.get("info_nce") is InfoNCELoss


def test_in_batch_losses_match_closed_form_on_identity_and_symmetry() -> None:
    eye = torch.eye(2, dtype=torch.float32)
    info_nce = InfoNCELoss(temperature=1.0)
    nt_xent = NTXentLoss(temperature=1.0)

    expected_info_nce = math.log(1.0 + math.exp(-1.0))
    expected_nt_xent = math.log(1.0 + 2.0 * math.exp(-1.0))

    info_value = info_nce(eye, eye)
    nt_value = nt_xent(eye, eye)
    assert info_value.ndim == 0 and info_value.dtype is torch.float32
    assert nt_value.ndim == 0 and nt_value.dtype is torch.float32
    assert info_value.item() == pytest.approx(expected_info_nce, rel=1e-6)
    assert nt_value.item() == pytest.approx(expected_nt_xent, rel=1e-6)

    first = torch.tensor([[1.0, 0.2], [0.1, 1.0], [-0.8, 0.4]])
    second = torch.tensor([[0.9, 0.3], [-0.1, 0.95], [-0.7, 0.5]])
    assert torch.allclose(info_nce(first, second), info_nce(second, first))
    assert torch.allclose(nt_xent(first, second), nt_xent(second, first))

    # Reversing only the second view breaks alignment and strictly increases both losses.
    assert info_nce(eye, eye.flip(0)).item() > info_value.item()
    assert nt_xent(eye, eye.flip(0)).item() > nt_value.item()


def test_in_batch_losses_match_uniform_entropy_for_identical_embeddings() -> None:
    same = torch.tensor([[1.0, 0.0]] * 4, dtype=torch.float32)

    assert InfoNCELoss(temperature=0.5)(same, same).item() == pytest.approx(math.log(4.0), rel=1e-6)
    assert NTXentLoss(temperature=0.5)(same, same).item() == pytest.approx(math.log(7.0), rel=1e-6)


@pytest.mark.parametrize("loss_fn", [NTXentLoss(temperature=0.1), InfoNCELoss(temperature=0.1)])
def test_zero_projection_row_gives_exact_zero_fp16_gradient(loss_fn: torch.nn.Module) -> None:
    first = torch.tensor([[0.0, 0.0], [1.0, 0.0]], dtype=torch.float16, requires_grad=True)
    second = torch.eye(2, dtype=torch.float16, requires_grad=True)

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        loss = loss_fn(first, second)
    assert loss.ndim == 0
    assert loss.dtype is torch.float32
    assert torch.isfinite(loss)

    loss.backward()
    assert first.grad is not None and second.grad is not None
    assert torch.isfinite(first.grad).all()
    assert torch.isfinite(second.grad).all()
    torch.testing.assert_close(first.grad[0], torch.zeros(2, dtype=torch.float16), rtol=0.0, atol=0.0)
    assert first.grad[1].abs().sum().item() > 0.0


@pytest.mark.parametrize("loss_fn", [NTXentLoss(temperature=0.1), InfoNCELoss(temperature=0.1)])
def test_all_zero_batch_remains_finite_with_zero_gradients(loss_fn: torch.nn.Module) -> None:
    first = torch.zeros(3, 4, dtype=torch.float16, requires_grad=True)
    second = torch.zeros(3, 4, dtype=torch.float16, requires_grad=True)

    loss = loss_fn(first, second)
    assert loss.dtype is torch.float32 and torch.isfinite(loss)
    loss.backward()
    assert first.grad is not None and second.grad is not None
    torch.testing.assert_close(first.grad, torch.zeros_like(first), rtol=0.0, atol=0.0)
    torch.testing.assert_close(second.grad, torch.zeros_like(second), rtol=0.0, atol=0.0)


def test_info_nce_learnable_temperature_updates_clamps_and_round_trips_state() -> None:
    loss_fn = InfoNCELoss(temperature=0.07, learnable_temperature=True)
    assert list(loss_fn.state_dict().keys()) == ["log_scale"]

    first = torch.tensor([[1.0, 0.2], [0.2, 1.0], [-0.5, 0.7]], requires_grad=True)
    second = torch.tensor([[0.8, 0.4], [0.1, 0.9], [-0.6, 0.5]], requires_grad=True)
    before = float(loss_fn.log_scale.item()) if loss_fn.log_scale is not None else 0.0
    optimizer = torch.optim.SGD(loss_fn.parameters(), lr=0.1)
    optimizer.zero_grad()
    loss_fn(first, second).backward()
    assert loss_fn.log_scale is not None and loss_fn.log_scale.grad is not None
    assert loss_fn.log_scale.grad.abs().item() > 0.0
    optimizer.step()
    assert float(loss_fn.log_scale.item()) != before

    # Round-trip checkpoint state.
    restored = InfoNCELoss(temperature=0.5, learnable_temperature=True)
    restored.load_state_dict(loss_fn.state_dict())
    assert restored.log_scale is not None
    torch.testing.assert_close(restored.log_scale, loss_fn.log_scale, rtol=0.0, atol=0.0)

    # Pushing log_scale above log(100) clamps effective scale to 100 and stops gradient through clamp.
    with torch.no_grad():
        loss_fn.log_scale.fill_(math.log(100.0) + 5.0)
    loss_fn.zero_grad()
    clamped_loss = loss_fn(first.detach(), second.detach())
    fixed_at_cap = InfoNCELoss(temperature=0.01)(first.detach(), second.detach())
    torch.testing.assert_close(clamped_loss, fixed_at_cap, rtol=1e-6, atol=1e-6)
    clamped_loss.backward()
    assert loss_fn.log_scale.grad is not None
    assert loss_fn.log_scale.grad.item() == 0.0


def test_fixed_temperature_losses_contribute_no_state() -> None:
    nt_xent = NTXentLoss(temperature=0.1)
    info_nce = InfoNCELoss(temperature=0.1)

    assert nt_xent.state_dict() == {}
    assert info_nce.state_dict() == {}
    assert list(nt_xent.parameters()) == []
    assert list(info_nce.parameters()) == []


@pytest.mark.parametrize(
    ("first", "second", "match"),
    [
        (torch.randn(1, 2), torch.randn(1, 2), "at least 2 samples"),
        (torch.randn(2, 0), torch.randn(2, 0), "dimension >= 2"),
        (torch.randn(2, 1), torch.randn(2, 1), "dimension >= 2"),
        (torch.randn(2, 3), torch.randn(2, 4), "identical shape"),
        (torch.randn(2, 3, 1), torch.randn(2, 3, 1), "2D"),
        (torch.ones(2, 2, dtype=torch.int64), torch.ones(2, 2, dtype=torch.int64), "floating-point"),
    ],
)
@pytest.mark.parametrize("loss_cls", [NTXentLoss, InfoNCELoss])
def test_in_batch_losses_reject_invalid_inputs_with_data_error(
    loss_cls: type[NTXentLoss] | type[InfoNCELoss],
    first: torch.Tensor,
    second: torch.Tensor,
    match: str,
) -> None:
    loss_fn = loss_cls(temperature=0.1)
    with pytest.raises(DataError, match=match):
        loss_fn(first, second)


@pytest.mark.parametrize(
    "bad_temperature",
    [0.0, -0.1, float("nan"), float("inf"), True, 1e-40, 1e46, "0.1"],
)
@pytest.mark.parametrize("loss_cls", [NTXentLoss, InfoNCELoss])
def test_in_batch_losses_reject_invalid_temperature(
    loss_cls: type[NTXentLoss] | type[InfoNCELoss],
    bad_temperature: object,
) -> None:
    with pytest.raises(ConfigError, match="temperature"):
        loss_cls(temperature=bad_temperature)  # type: ignore[arg-type]


def test_info_nce_rejects_invalid_learnable_temperature_settings() -> None:
    with pytest.raises(ConfigError, match="learnable_temperature"):
        InfoNCELoss(temperature=0.1, learnable_temperature=1)  # type: ignore[arg-type]
    with pytest.raises(ConfigError, match=r"0\.01"):
        InfoNCELoss(temperature=0.005, learnable_temperature=True)


@pytest.mark.parametrize("loss", [NTXentLoss(1.0), InfoNCELoss(1.0)])
@pytest.mark.parametrize(
    "inputs",
    [
        (),
        (torch.ones(2, 2, 2),),
        (torch.eye(2),),
        (torch.eye(2),) * 3,
        ((torch.eye(2), torch.eye(2)),),
        ([torch.eye(2), torch.eye(2)],),
        (0, torch.eye(2)),
        (None,),
    ],
)
def test_pair_requires_two_positional_tensors(loss: torch.nn.Module, inputs: tuple[object, ...]) -> None:
    with pytest.raises(DataError, match=r"two.*tensor"):
        loss(*inputs)


@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("p,eps", [(1.0, 0.0), (2.0, 1e-6)])
def test_triplet_margin_matches_torch_values_and_gradients(swap: bool, p: float, eps: float) -> None:
    vectors = torch.tensor(
        [[[0.0, 0.0], [2.0, 1.0], [2.0, 2.0]], [[0.0, 0.0], [1.0, 0.0], [4.0, 1.0]]], requires_grad=True
    )
    inputs = vectors.unbind(1)
    expected = torch.nn.TripletMarginLoss(p=p, eps=eps, swap=swap)(*inputs)
    loss = TripletMarginLoss(distance_function=torch.nn.PairwiseDistance(p=p, eps=eps), swap=swap)
    actual = loss(*inputs)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, vectors)[0], torch.autograd.grad(expected, vectors)[0])


def test_triplet_rejects_a_distance_reduced_across_the_batch() -> None:
    vectors = torch.tensor([[[0.0], [2.0], [1.0]], [[0.0], [2.0], [4.0]]])
    loss = TripletMarginLoss(distance_function=lambda x, y: (x - y).norm())
    with pytest.raises(DataError, match="per row"):
        loss(*vectors.unbind(1))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"margin": 0}, "margin"),
        ({"margin": float("nan")}, "margin"),
        ({"margin": True}, "margin"),
        ({"swap": 1}, "swap"),
        ({"swap": 0}, "swap"),
        ({"distance_function": "cosine"}, "callable"),
        ({"distance_function": torch.nn.PairwiseDistance(p=0)}, "PairwiseDistance.p"),
        ({"distance_function": torch.nn.PairwiseDistance(eps=-1e-6)}, "PairwiseDistance.eps"),
        ({"distance_function": torch.nn.PairwiseDistance(keepdim=True)}, "keepdim"),
    ],
)
def test_triplet_rejects_invalid_settings(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ConfigError, match=match):
        TripletMarginLoss(**kwargs)


@pytest.mark.parametrize(
    "negative",
    [torch.zeros(2, 1), torch.ones(1, 2), torch.ones(2, 2, dtype=torch.long), torch.ones(2, 2, device="meta")],
)
def test_triplet_forbids_broadcasting_or_mismatched_inputs(negative: torch.Tensor) -> None:
    with pytest.raises(DataError, match="TripletMarginLoss"):
        TripletMarginLoss()(torch.eye(2), torch.eye(2), negative)


def test_triplet_requires_three_positional_tensors() -> None:
    with pytest.raises(DataError, match="three"):
        TripletMarginLoss()(torch.eye(2), torch.eye(2))
