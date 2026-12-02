"""Native Lightning callback registry."""

from __future__ import annotations

from typing import Any

from lightning.pytorch.callbacks import Callback

from mlfw.core import CATALOG, Category, Registry


def _is_callback(obj: Any) -> bool:
    return isinstance(obj, type) and issubclass(obj, Callback) and obj is not Callback


callback_registry: Registry[Callback] = CATALOG.registry(
    Category.CALLBACKS,
    fallback_modules=("lightning.pytorch.callbacks",),
    fallback_filter=_is_callback,
)
