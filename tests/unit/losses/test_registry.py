"""Unit tests for loss_registry, torch.nn `_Loss` filtering, and tensor coercion."""

import pytest
import torch
from torch import nn

from mlfw.config import ComponentConfig, inspect_callable, instantiate
from mlfw.core import ConfigError, RegistryError
from mlfw.losses import loss_registry
from mlfw.pipeline import load_builtin_packages


def test_cross_entropy_resolves_with_bootstrap_tensor_coercion() -> None:
    load_builtin_packages()
    loss_fn = instantiate(
        ComponentConfig(target="cross_entropy", weight=[1.0, 2.5], label_smoothing=0.1),
        loss_registry,
    )
    assert isinstance(loss_fn, nn.CrossEntropyLoss)
    assert isinstance(loss_fn.weight, torch.Tensor)
    assert torch.allclose(loss_fn.weight, torch.tensor([1.0, 2.5]))


def test_cross_entropy_inspect_exposes_torch_parameters() -> None:
    summary = inspect_callable(loss_registry.get("cross_entropy"))
    assert {"weight", "ignore_index", "label_smoothing"} <= {p.name for p in summary.parameters}


def test_cross_entropy_rejects_unknown_parameter() -> None:
    with pytest.raises(ConfigError, match="does not accept"):
        instantiate(ComponentConfig(target="cross_entropy", bad_smoothing=0.1), loss_registry)


@pytest.mark.parametrize(
    ("name", "expected_cls", "kwargs"),
    [
        ("CrossEntropyLoss", nn.CrossEntropyLoss, {"label_smoothing": 0.05}),
        ("MSELoss", nn.MSELoss, {"reduction": "sum"}),
        ("SmoothL1Loss", nn.SmoothL1Loss, {"beta": 0.5}),
        ("L1Loss", nn.L1Loss, {}),
    ],
)
def test_loss_registry_resolves_native_torch_losses(
    name: str,
    expected_cls: type[nn.Module],
    kwargs: dict[str, object],
) -> None:
    built = instantiate(ComponentConfig(target=name, **kwargs), loss_registry)
    assert isinstance(built, expected_cls)


@pytest.mark.parametrize("non_loss_name", ["Linear", "ReLU", "Module", "Sequential"])
def test_loss_registry_rejects_non_loss_torch_modules(non_loss_name: str) -> None:
    with pytest.raises(RegistryError):
        loss_registry.get(non_loss_name)


@pytest.mark.parametrize("alias", ["cross_entropy", "bce", "focal", "mse", "l1", "smooth_l1", "huber"])
def test_loss_registry_exposes_builtin_aliases(alias: str) -> None:
    loss_fn = instantiate(ComponentConfig(target=alias), loss_registry)
    assert isinstance(loss_fn, nn.Module)


@pytest.mark.parametrize(
    ("target", "kwargs"),
    [
        ("dice", {"log_loss": True}),
        ("iou", {}),
        ("tversky", {"alpha": 0.3, "beta": 0.7}),
        ("lovasz", {}),
        ("DiceLoss", {"classes": [1, 2]}),
        ("JaccardLoss", {}),
    ],
)
def test_loss_registry_resolves_smp_losses_with_injected_mode(target: str, kwargs: dict[str, object]) -> None:
    loss_fn = instantiate(
        ComponentConfig(target=target, **kwargs),
        loss_registry,
        context={"mode": "multiclass", "ignore_index": 255},
    )
    assert isinstance(loss_fn, nn.Module)
    logits = torch.randn(2, 3, 4, 4, requires_grad=True)
    mask = torch.randint(0, 3, (2, 4, 4))
    mask[0, 0, 0] = 255
    loss = loss_fn(logits, mask)
    assert torch.isfinite(loss)
    loss.backward()

    binary_fn = instantiate(
        ComponentConfig(target="dice"),
        loss_registry,
        context={"mode": "binary", "ignore_index": 255},
    )
    bin_logits = torch.randn(2, 1, 4, 4, requires_grad=True)
    bin_mask = torch.randint(0, 2, (2, 4, 4))
    bin_mask[0, 0, 0] = 255
    bin_loss = binary_fn(bin_logits, bin_mask)
    assert torch.isfinite(bin_loss)
    bin_loss.backward()
