"""Composition-root bootstrap: loads built-in packages and binds ML type coercers."""

from __future__ import annotations

import importlib
from typing import Any

import torch

from mlfw.core import CATALOG, ComponentCatalog

_CAPABILITY_PACKAGES: tuple[str, ...] = (
    "mlfw.data",
    "mlfw.transforms",
    "mlfw.losses",
    "mlfw.models",
    "mlfw.tasks",
    "mlfw.metrics",
    "mlfw.training",
    "mlfw.tracking",
    "mlfw.callbacks",
    "mlfw.export",
)


def _coerce_float_tensor(value: Any) -> torch.Tensor:
    return torch.as_tensor(value, dtype=torch.float)


def load_builtin_packages(catalog: ComponentCatalog = CATALOG) -> ComponentCatalog:
    """Load built-ins and copy current process registrations into a supplied catalog.

    Start local extensions with ``load_builtin_packages(ComponentCatalog())``, then
    register local components and converters. The copy includes any plugins
    already registered in the global catalog.
    """
    CATALOG.register_type_coercer(torch.Tensor, _coerce_float_tensor)
    for module_name in _CAPABILITY_PACKAGES:
        importlib.import_module(module_name)
    if catalog is not CATALOG:
        catalog.merge(CATALOG)
    return catalog
