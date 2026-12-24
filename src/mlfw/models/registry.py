"""Model family, projection and prediction head registries."""

from __future__ import annotations

from typing import Any

from torch import nn

from mlfw.core import CATALOG, Category, Registry

ADAPTER_PARAMS = ("model",)
HEAD_PARAMS = ("in_features", "out_features")
PROJECTION_PARAMS = ("in_features",)

model_registry: Registry[nn.Module] = CATALOG.registry(Category.MODELS)
adapter_registry: Registry[Any] = CATALOG.registry(Category.ADAPTERS, injected_params=ADAPTER_PARAMS)
head_registry: Registry[nn.Module] = CATALOG.registry(Category.HEADS, injected_params=HEAD_PARAMS)
projection_registry: Registry[nn.Module] = CATALOG.registry(Category.PROJECTIONS, injected_params=PROJECTION_PARAMS)
