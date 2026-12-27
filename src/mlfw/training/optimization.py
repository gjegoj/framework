"""Parameter grouping and lazy training duration for Lightning optimization."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

import lightning
from torch import nn
from torch.optim import Optimizer
from torch.optim.optimizer import ParamsT

from mlfw.core import ConfigError
from mlfw.tasks import Task

SHARED_GROUP = "shared"

type TrainingDuration = Callable[[Literal["epoch", "step"]], int]
type OptimizerFactory = Callable[[ParamsT], Optimizer]
type SchedulerFactory = Callable[[Optimizer, TrainingDuration], Mapping[str, Any]]


def training_duration(trainer: lightning.Trainer | None, interval: Literal["epoch", "step"]) -> int:
    """Return total epochs or optimizer steps from an attached Lightning Trainer."""
    if trainer is None:
        raise ConfigError(
            f"Scheduler requires total {interval} count, but TrainingModule is not attached to a Trainer."
        )
    if interval == "epoch":
        max_epochs = trainer.max_epochs
        if max_epochs is None or max_epochs < 1:
            raise ConfigError(
                f"Scheduler requires finite training.max_epochs >= 1 for epoch-based duration, got {max_epochs!r}."
            )
        return int(max_epochs)
    steps = trainer.estimated_stepping_batches
    if isinstance(steps, bool) or not math.isfinite(steps) or steps < 1:
        raise ConfigError(f"Scheduler requires finite training steps >= 1 for step-based duration, got {steps!r}.")
    return int(steps)


def _unique_parameters(*modules: nn.Module) -> list[nn.Parameter]:
    unique: list[nn.Parameter] = []
    seen_ids: set[int] = set()
    for module in modules:
        for parameter in module.parameters():
            parameter_id = id(parameter)
            if parameter_id not in seen_ids:
                seen_ids.add(parameter_id)
                unique.append(parameter)
    return unique


def build_parameter_groups(
    model: nn.Module, tasks: Mapping[str, Task], *, extra_modules: Sequence[nn.Module] = ()
) -> list[dict[str, Any]]:
    """Split task heads and losses when any task sets `lr`, keeping additional modules in the shared group."""
    task_rates = {name: task.lr for name, task in tasks.items() if task.lr is not None}
    all_parameters = _unique_parameters(model, *tasks.values(), *extra_modules)
    if not all_parameters:
        raise ConfigError("Model and tasks contain no parameters to optimize.")
    if not task_rates:
        return [{"params": all_parameters}]

    model_heads = getattr(model, "heads", None)
    heads = model_heads if isinstance(model_heads, nn.ModuleDict) else None
    claimed_by: dict[int, str] = {}
    groups: list[dict[str, Any]] = []

    for name, task in tasks.items():
        owned = (
            _unique_parameters(heads[name], task) if heads is not None and name in heads else _unique_parameters(task)
        )
        for parameter in owned:
            if (owner := claimed_by.get(id(parameter))) is not None:
                raise ConfigError(f"Parameter is claimed by both tasks '{owner}' and '{name}'.")
        if not owned:
            if name in task_rates:
                raise ConfigError(
                    f"tasks.{name}.lr={task_rates[name]} cannot be applied because task '{name}' owns no parameters."
                )
            continue
        for parameter in owned:
            claimed_by[id(parameter)] = name
        group: dict[str, Any] = {"name": name, "params": owned}
        if name in task_rates:
            group["lr"] = task_rates[name]
        groups.append(group)

    shared = [parameter for parameter in all_parameters if id(parameter) not in claimed_by]
    if shared:
        if any(group["name"] == SHARED_GROUP for group in groups):
            raise ConfigError(
                "Task name 'shared' collides with the shared parameter group name "
                "when per-task learning rates are used. Rename the task."
            )
        groups.insert(0, {"name": SHARED_GROUP, "params": shared})
    return groups
