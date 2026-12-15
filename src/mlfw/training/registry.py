"""Native optimizer and scheduler component registries."""

from __future__ import annotations

from typing import Any

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from mlfw.core import CATALOG, Category, Registry

OPTIMIZER_PARAMS = ("params",)
SCHEDULER_PARAMS = ("optimizer",)


def _is_optimizer(obj: Any) -> bool:
    return isinstance(obj, type) and issubclass(obj, Optimizer) and obj is not Optimizer


def _is_scheduler(obj: Any) -> bool:
    return isinstance(obj, type) and issubclass(obj, LRScheduler) and obj is not LRScheduler


optimizer_registry: Registry[Optimizer] = CATALOG.registry(
    Category.OPTIMIZERS,
    fallback_modules=("torch.optim",),
    fallback_filter=_is_optimizer,
    injected_params=OPTIMIZER_PARAMS,
)
scheduler_registry: Registry[LRScheduler] = CATALOG.registry(
    Category.SCHEDULERS,
    fallback_modules=("torch.optim.lr_scheduler",),
    fallback_filter=_is_scheduler,
    injected_params=SCHEDULER_PARAMS,
)
