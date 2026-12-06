"""Model family, projection and prediction head registries."""

from __future__ import annotations

from torch import nn

from mlfw.core import CATALOG, Category, Registry

model_registry: Registry[nn.Module] = CATALOG.registry(Category.MODELS)
head_registry: Registry[nn.Module] = CATALOG.registry(Category.HEADS, injected_params=("in_features", "out_features"))
projection_registry: Registry[nn.Module] = CATALOG.registry(Category.PROJECTIONS, injected_params=("in_features",))
