"""Unit tests for binned regression helpers and losses (TwoHotLoss, HLGaussLoss, ExpectationLoss)."""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from mlfw.config import ComponentConfig, instantiate
from mlfw.core import ConfigError, DataError
from mlfw.losses import ExpectationLoss, HLGaussLoss, TwoHotLoss, as_bin_centers, expected_bin_value, loss_registry


@pytest.mark.parametrize(
    "bad_centers",
    [
        [],
        [0.0],
        "01",
        [0.0, 0.0],
        [2.0, 1.0],
        [False, True],
        [0.0, float("inf")],
        [float("nan"), 1.0],
        [0.0, 1e40],
        [100_000_000.0, 100_000_001.0, 100_000_002.0],
        torch.zeros(2, 2),
        torch.tensor([True, False]),
    ],
)
def test_as_bin_centers_rejects_invalid_and_fp32_collapsed_centers(bad_centers: Any) -> None:
    with pytest.raises(ConfigError, match="bin_centers"):
        as_bin_centers(bad_centers, context="test")


def test_binned_losses_accept_tensor_centers_and_keep_empty_state_dicts() -> None:
    centers = torch.tensor([0.0, 10.0, 20.0])
    for loss_fn in (TwoHotLoss(centers), HLGaussLoss(centers), ExpectationLoss(centers)):
        assert loss_fn.state_dict() == {}

    with pytest.raises(ConfigError, match="bin edges"):
        HLGaussLoss([100_000_000.0, 100_000_008.0, 100_000_016.0])
    with pytest.raises(ConfigError, match="bin edges"):
        HLGaussLoss([0.0, 3.4e38])


def test_expected_bin_value_computes_fp32_under_bfloat16_autocast() -> None:
    centers = as_bin_centers([0.0, 5.0, 10.0, 15.0], context="test")
    logits_2d = torch.tensor([[1.2, -0.4, 2.1, 0.3], [-1.0, 0.5, 0.2, 3.0]], dtype=torch.float32)
    logits_3d = logits_2d.unsqueeze(1).repeat(1, 3, 1)

    ref_2d = (logits_2d.softmax(dim=-1) * centers).sum(dim=-1)
    ref_3d = (logits_3d.softmax(dim=-1) * centers).sum(dim=-1)

    with torch.autocast("cpu", dtype=torch.bfloat16):
        out_2d = expected_bin_value(logits_2d, centers)
        out_3d = expected_bin_value(logits_3d, centers)

    assert out_2d.dtype is torch.float32
    assert out_3d.dtype is torch.float32
    assert torch.allclose(out_2d, ref_2d, atol=1e-5)
    assert torch.allclose(out_3d, ref_3d, atol=1e-5)


def test_two_hot_loss_matches_exact_linear_interpolation_and_endpoints() -> None:
    centers = [0.0, 10.0, 20.0, 30.0]
    loss_fn = TwoHotLoss(bin_centers=centers)
    logits = torch.tensor(
        [
            [2.0, 0.5, -1.0, -2.0],
            [-1.0, 1.5, 0.5, -2.0],
            [-2.0, -1.0, 0.0, 2.5],
        ],
        requires_grad=True,
    )
    target = torch.tensor([0.0, 13.0, 30.0])

    expected_probs = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.7, 0.3, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    )
    expected_loss = F.cross_entropy(logits.detach(), expected_probs)

    loss = loss_fn(logits, target)
    assert torch.allclose(loss, expected_loss, atol=1e-6)
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_hl_gauss_loss_matches_erf_cdf_and_handles_extreme_sigmas() -> None:
    centers = torch.linspace(0.0, 100.0, 21).tolist()
    loss_fn = HLGaussLoss(bin_centers=centers)
    assert loss_fn.sigma == pytest.approx(0.75 * 5.0)

    # Exact reference CDF target for y = 0.0 on 21 uniform bins over [0, 100].
    edges = torch.linspace(-2.5, 102.5, 22, dtype=torch.float64)
    z = (edges - 0.0) / (math.sqrt(2.0) * 3.75)
    erf_vals = torch.erf(z)
    q_ref = (erf_vals[1:] - erf_vals[:-1]).clamp_min(0.0)
    q_ref = (q_ref / q_ref.sum()).to(torch.float32)

    logits = torch.log(q_ref.clamp_min(1e-12)).unsqueeze(0).requires_grad_(True)
    loss = loss_fn(logits, torch.tensor([0.0]))
    entropy = -(q_ref * torch.log(q_ref.clamp_min(1e-12))).sum()
    assert loss.item() == pytest.approx(entropy.item(), abs=1e-4)
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()

    # Narrow sigma concentrates around y=42 (nearest bin index 8, center 40.0).
    narrow = HLGaussLoss(bin_centers=centers, sigma=1e-6)
    peaked_at_8 = torch.full((1, 21), -10.0)
    peaked_at_8[0, 8] = 10.0
    peaked_at_0 = torch.full((1, 21), -10.0)
    peaked_at_0[0, 0] = 10.0
    assert narrow(peaked_at_8, torch.tensor([42.0])).item() < narrow(peaked_at_0, torch.tensor([42.0])).item()

    # Huge sigma approaches uniform 1/K (NOT spiky one-hot).
    wide = HLGaussLoss(bin_centers=centers, sigma=1e12)
    uniform_logits = torch.zeros(1, 21)
    assert wide(uniform_logits, torch.tensor([42.0])).item() == pytest.approx(math.log(21.0), abs=1e-4)
    assert wide(uniform_logits, torch.tensor([42.0])).item() < wide(peaked_at_8, torch.tensor([42.0])).item()

    # Out-of-range standalone targets clamp to the boundary bin instead of collapsing to uniform.
    clamped_hl = HLGaussLoss(bin_centers=[0.0, 10.0, 20.0], sigma=0.5)
    at_bin_0 = torch.tensor([[10.0, -10.0, -10.0]])
    uniform_loss = clamped_hl(torch.zeros(1, 3), torch.tensor([-10.0])).item()
    assert clamped_hl(at_bin_0, torch.tensor([-10.0])).item() < uniform_loss


@pytest.mark.parametrize("bad_sigma", [0.0, -1.0, float("nan"), float("inf"), True])
def test_hl_gauss_loss_rejects_invalid_sigma(bad_sigma: Any) -> None:
    with pytest.raises(ConfigError, match="sigma"):
        HLGaussLoss(bin_centers=[0.0, 1.0, 2.0], sigma=bad_sigma)


def test_expectation_loss_compares_against_exact_target_and_supports_custom_distance() -> None:
    centers = torch.linspace(0.0, 100.0, 21).tolist()
    edges = torch.linspace(-2.5, 102.5, 22, dtype=torch.float64)
    z = (edges - 0.0) / (math.sqrt(2.0) * 3.75)
    q = (torch.erf(z[1:]) - torch.erf(z[:-1])).clamp_min(0.0)
    q = (q / q.sum()).to(torch.float32)

    logits = torch.log(q.clamp_min(1e-12)).unsqueeze(0).requires_grad_(True)
    exp_loss = ExpectationLoss(bin_centers=centers)
    val = exp_loss(logits, torch.tensor([0.0]))
    assert val.item() == pytest.approx(1.84395, abs=1e-3)
    val.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()

    mse_exp = ExpectationLoss(bin_centers=centers, distance=nn.MSELoss())
    with torch.autocast("cpu", dtype=torch.bfloat16):
        mse_val = mse_exp(logits.detach(), torch.tensor([0.0]))
    assert mse_val.dtype is torch.float32
    assert mse_val.item() == pytest.approx(1.84395**2, abs=1e-2)

    with pytest.raises(ConfigError, match=r"nn\.Module"):
        ExpectationLoss(bin_centers=centers, distance="l1")  # type: ignore[arg-type]


@pytest.mark.parametrize("loss_cls", [TwoHotLoss, HLGaussLoss, ExpectationLoss])
def test_binned_losses_reduce_over_points_and_coordinates(loss_cls: type[nn.Module]) -> None:
    loss = loss_cls([0.0, 1.0, 2.0])
    logits = torch.tensor([[[1.0, 2.0, 0.0], [2.0, 0.0, 1.0]], [[0.0, 1.0, 2.0], [0.0, 0.0, 0.0]]], requires_grad=True)
    targets = torch.tensor([[0.5, 0.0], [2.0, 1.25]])
    actual = loss(logits, targets)
    # Each coordinate contributes equally, just as in four independent scalar examples.
    reference = loss(logits.reshape(4, 3), targets.reshape(4))
    torch.testing.assert_close(actual, reference)
    torch.testing.assert_close(torch.autograd.grad(actual, logits)[0], torch.autograd.grad(reference, logits)[0])


@pytest.mark.parametrize("loss_cls", [TwoHotLoss, HLGaussLoss, ExpectationLoss])
def test_binned_losses_reject_invalid_tensor_shapes(
    loss_cls: type[TwoHotLoss | HLGaussLoss | ExpectationLoss],
) -> None:
    loss_fn = loss_cls(bin_centers=[0.0, 1.0, 2.0])
    with pytest.raises(DataError):
        loss_fn(torch.zeros(2, 4), torch.zeros(2))
    with pytest.raises(DataError):
        loss_fn(torch.zeros(2, 3), torch.zeros(2, 3))
    with pytest.raises(DataError):
        loss_fn(torch.zeros(2, 3), torch.zeros(3))
    with pytest.raises(DataError):
        loss_fn(torch.zeros(2, 2, 3), torch.zeros(4))


def test_binned_losses_instantiate_from_registry_with_injected_centers_and_nested_distance() -> None:
    assert "bin_centers" in loss_registry.injected_params
    centers = (0.0, 5.0, 10.0)

    two_hot = instantiate(ComponentConfig(target="two_hot"), loss_registry, context={"bin_centers": centers})
    hl_gauss = instantiate(
        ComponentConfig(target="hl_gauss", sigma=2.5),
        loss_registry,
        context={"bin_centers": centers},
    )
    expectation = instantiate(
        ComponentConfig(target="expectation", distance={"_target_": "huber", "delta": 2.0}),
        loss_registry,
        context={"bin_centers": centers},
    )

    assert isinstance(two_hot, TwoHotLoss)
    assert isinstance(hl_gauss, HLGaussLoss)
    assert isinstance(expectation, ExpectationLoss)
    assert isinstance(expectation.distance, nn.HuberLoss)
    assert expectation.distance.delta == pytest.approx(2.0)
