"""Transform registry resolving custom augmentations and native `albumentations` classes."""

from __future__ import annotations

from typing import Any

from mlfw.core import CATALOG, Registry

transform_registry: Registry[Any] = CATALOG.registry("transforms", fallback_modules=("albumentations",))
