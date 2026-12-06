"""Task objective component registry."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mlfw.core import CATALOG, Category, Registry

if TYPE_CHECKING:
    from mlfw.tasks.base import Objective

task_registry: Registry[Objective] = CATALOG.registry(
    Category.TASKS,
    injected_params=("name", "weight", "loss", "target_info"),
)
