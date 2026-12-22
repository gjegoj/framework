"""Registry for model export backends."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mlfw.core import CATALOG, Category, Registry

if TYPE_CHECKING:
    from mlfw.export.base import Exporter

export_registry: Registry[Exporter] = CATALOG.registry(Category.EXPORT)
