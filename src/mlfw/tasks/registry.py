"""Task component registry."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mlfw.core import CATALOG, Category, Registry

if TYPE_CHECKING:
    from mlfw.tasks.base import Task

task_registry: Registry[Task] = CATALOG.registry(
    Category.TASKS,
    injected_params=("name", "weight", "target_info"),
)
