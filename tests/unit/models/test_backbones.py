"""Tests for built-in model component registrations."""

import torch

import mlfw.models  # noqa: F401
from mlfw.core import CATALOG


def test_timm_builds_headless_resnet_without_network_access() -> None:
    factory = CATALOG.registry("backbones").get("timm")

    backbone = factory("resnet18", pretrained=False)

    assert backbone.num_classes == 0
    assert backbone.num_features == 512
    assert backbone(torch.randn(2, 3, 32, 32)).shape == (2, 512)


def test_linear_resolves_to_torch_linear() -> None:
    factory = CATALOG.registry("heads").get("linear")

    head = factory(in_features=4, out_features=3)

    assert isinstance(head, torch.nn.Linear)
    assert head(torch.randn(2, 4)).shape == (2, 3)
