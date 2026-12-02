"""Registry of task loss modules (direct `torch.nn` aliases + `_Loss` fallback lookup)."""

from __future__ import annotations

from typing import Any

from torch import nn
from torch.nn.modules.loss import _Loss

from mlfw.core import CATALOG, Registry


def _is_torch_loss(obj: Any) -> bool:
    return isinstance(obj, type) and issubclass(obj, _Loss)


loss_registry: Registry[nn.Module] = CATALOG.registry(
    "losses",
    fallback_modules=("torch.nn",),
    fallback_filter=_is_torch_loss,
)
loss_registry.register("cross_entropy")(nn.CrossEntropyLoss)
