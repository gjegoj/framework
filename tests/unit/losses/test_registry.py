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
