"""Backbone and prediction head component registries."""

from __future__ import annotations

from torch import nn

from mlfw.core import CATALOG, Category, Registry

backbone_registry: Registry[nn.Module] = CATALOG.registry(Category.BACKBONES)
head_registry: Registry[nn.Module] = CATALOG.registry(
    Category.HEADS,
    injected_params=("in_features", "out_features"),
)
