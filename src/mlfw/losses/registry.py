"""Registry of task loss modules (direct `torch.nn` aliases + `_Loss` fallback lookup)."""

from __future__ import annotations

from typing import Any

from torch import nn
from torch.nn.modules.loss import _Loss

from mlfw.core import CATALOG, Category, Registry


def is_torch_loss(obj: Any) -> bool:
    """Return True when `obj` is a concrete `torch.nn` loss class."""
    return isinstance(obj, type) and issubclass(obj, _Loss) and obj is not _Loss


loss_registry: Registry[nn.Module] = CATALOG.registry(
    Category.LOSSES,
    fallback_modules=("torch.nn",),
    fallback_filter=is_torch_loss,
)
loss_registry.register("cross_entropy")(nn.CrossEntropyLoss)
