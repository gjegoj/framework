"""Unit tests for direct `torch.nn` loss aliases, FocalLoss, and loss_registry."""

import pytest
import torch
from torch import nn

from mlfw.config import ComponentConfig, inspect_callable, instantiate
from mlfw.core import ConfigError, RegistryError
from mlfw.losses import FocalLoss, loss_registry
from mlfw.pipeline import load_builtin_packages


def test_cross_entropy_resolves_directly_to_torch_with_bootstrap_tensor_coercion() -> None:
    load_builtin_packages()
    loss_fn = instantiate(
        ComponentConfig(target="cross_entropy", weight=[1.0, 2.5], label_smoothing=0.1),
        loss_registry,
    )
    assert isinstance(loss_fn, nn.CrossEntropyLoss)
    assert isinstance(loss_fn.weight, torch.Tensor)
    assert torch.allclose(loss_fn.weight, torch.tensor([1.0, 2.5]))

    summary = inspect_callable(loss_registry.get("cross_entropy"))
    assert {"weight", "ignore_index", "label_smoothing"} <= {p.name for p in summary.parameters}

    with pytest.raises(ConfigError, match="does not accept"):
        instantiate(ComponentConfig(target="cross_entropy", label_smothing=0.1), loss_registry)


def test_loss_registry_resolves_only_torch_losses_from_fallback() -> None:
    smooth_l1 = instantiate(ComponentConfig(target="SmoothL1Loss", beta=0.5), loss_registry)
    assert isinstance(smooth_l1, nn.SmoothL1Loss)
    assert smooth_l1.beta == 0.5
    assert loss_registry.get("MSELoss") is nn.MSELoss
    assert loss_registry.get("CrossEntropyLoss") is nn.CrossEntropyLoss

    with pytest.raises(RegistryError):
        loss_registry.get("Linear")
    with pytest.raises(RegistryError):
        loss_registry.get("ReLU")


def test_focal_loss_matches_cross_entropy_and_is_continuous_between_hard_and_soft() -> None:
    logits = torch.tensor([[1.5, -0.5, 0.2], [-0.3, 2.1, 0.1]])
    weights = [1.0, 2.0, 0.5]

    hard_targets = torch.tensor([0, 1])
    assert torch.isclose(FocalLoss(gamma=0.0)(logits, hard_targets), nn.CrossEntropyLoss()(logits, hard_targets))

    one_hot = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    assert torch.isclose(
        FocalLoss(gamma=0.0, alpha=weights)(logits, hard_targets),
        FocalLoss(gamma=0.0, alpha=weights)(logits, one_hot),
    )

    soft_targets = torch.tensor([[0.8, 0.2, 0.0], [0.1, 0.7, 0.2]])
    ce_weighted = nn.CrossEntropyLoss(weight=torch.tensor(weights))
    assert torch.isclose(
        FocalLoss(gamma=0.0, alpha=weights)(logits, soft_targets),
        ce_weighted(logits, soft_targets),
    )

    with pytest.raises(ValueError, match=r"gamma must be >= 0\.0"):
        FocalLoss(gamma=-1.0)
