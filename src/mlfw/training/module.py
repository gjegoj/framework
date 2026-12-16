"""Lightning orchestration for composite models, tasks, and per-stage MetricCollections."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, cast

import lightning
import torch
from torch import Tensor, nn
from torch.optim import Optimizer
from torch.optim.optimizer import ParamsT
from torchmetrics import Metric, MetricCollection

from mlfw.core import Batch, ConfigError, ModelOutput, Stage
from mlfw.tasks import Task

type TaskMetricGroups = Mapping[str | None, MetricCollection | Mapping[str, Metric]]


def _metric_declarations(task: Task, declared: TaskMetricGroups) -> dict[str | None, dict[str, Metric]]:
    """Keep the caller's public metric names, independent of collection grouping and reductions."""
    groups: dict[str | None, dict[str, Metric]] = {}
    seen_names: set[str] = set()
    for view, group in declared.items():
        task.validate_metric_view(view)
        if not group:
            continue
        members = dict(group.items(copy_state=False)) if isinstance(group, MetricCollection) else dict(group)
        for name, metric in members.items():
            path = f"tasks.{task.name}.metrics.{name}"
            if name == "loss":
                raise ConfigError(f"{path}: 'loss' is reserved for the task loss.")
            if name in seen_names:
                raise ConfigError(f"Duplicate metric name '{name}' across views for task '{task.name}'.")
            if not isinstance(metric, Metric):
                raise ConfigError(f"{path} must be a torchmetrics.Metric, got {type(metric).__name__}.")
            seen_names.add(name)
        groups[view] = members
    return groups


def _fresh_collection(task_name: str, members: Mapping[str, Metric]) -> MetricCollection:
    """Clone each member separately. Cloning a populated collection preserves shared state lists."""
    metrics: dict[str, Metric | MetricCollection] = {name: metric.clone() for name, metric in members.items()}
    # Equal counts on the first batch do not imply equal thresholds or update rules.
    try:
        collection = MetricCollection(metrics, compute_groups=False)
    except KeyError as exc:
        raise ConfigError(f"tasks.{task_name}.metrics: invalid metric name: {exc}") from exc
    collection.reset()
    return collection


def _metric_scalars(path: str, result: Any) -> dict[str, Tensor | float]:
    """Derive Lightning keys from one named result without flattening structured data."""
    if isinstance(result, Mapping):
        if not result or any(not isinstance(key, str) or not key.strip() for key in result):
            raise ConfigError(f"Metric '{path}' must return a non-empty mapping with named scalar fields.")
        values = {f"{path}/{key}": value for key, value in result.items()}
    elif isinstance(result, Tensor) and result.ndim == 1:
        if not result.numel():
            raise ConfigError(f"Metric '{path}' returned an empty vector.")
        values = {f"{path}_{index}": value for index, value in enumerate(result)}
    else:
        values = {path: result}

    for key, value in values.items():
        if isinstance(value, Tensor):
            if value.ndim == 0 and not value.is_complex() and value.dtype != torch.bool:
                continue
            actual = f"{value.dtype} tensor with shape {tuple(value.shape)}"
        elif type(value) in (int, float):
            continue
        else:
            actual = type(value).__name__
        raise ConfigError(f"Metric '{key}' expected a real scalar, got {actual}. Matrices and curves require tracking.")
    return values


class TrainingModule(lightning.LightningModule):
    """Compute weighted losses and track metrics independently for each stage, task and view.

    Only views updated by the training module during the current pass produce metrics.
    """

    def __init__(
        self,
        *,
        model: nn.Module,
        tasks: Mapping[str, Task],
        optimizer_factory: Callable[[ParamsT], Optimizer],
        scheduler_factory: Callable[[Optimizer], Any] | None = None,
        metrics: Mapping[str, TaskMetricGroups] | None = None,
    ) -> None:
        super().__init__()
        if not any(task.weight > 0 for task in tasks.values()):
            raise ConfigError("TrainingModule requires at least one task with positive weight.")
        for task in tasks.values():
            task.require_loss()
        self.model = model
        try:
            self.tasks = nn.ModuleDict(tasks)
        except KeyError as exc:
            raise ConfigError(f"Invalid task name: {exc}") from exc

        declared = dict(metrics or {})
        unknown_tasks = sorted(set(declared) - set(tasks))
        if unknown_tasks:
            raise ConfigError(
                f"Metrics declared for unknown task(s) {unknown_tasks}; tasks: {sorted(tasks)}.",
            )
        self._task_log_keys: dict[Stage, set[str]] = {stage: set() for stage in Stage}
        self._updated_views: dict[Stage, set[tuple[str, str | None]]] = {stage: set() for stage in Stage}
        groups = {name: _metric_declarations(tasks[name], metrics) for name, metrics in declared.items()}
        self.metrics: dict[Stage, dict[str, dict[str | None, MetricCollection]]] = {stage: {} for stage in Stage}
        self._metric_modules = nn.ModuleList()
        for stage in Stage:
            for name, views in groups.items():
                collections = {view: _fresh_collection(name, members) for view, members in views.items()}
                self.metrics[stage][name] = collections
                self._metric_modules.extend(collections.values())

        self.optimizer_factory = optimizer_factory
        self.scheduler_factory = scheduler_factory

    def _shared_step(self, batch: Batch, stage: Stage) -> Tensor:
        model_output = cast(ModelOutput, self.model(batch.inputs))
        log_kwargs: dict[str, Any] = {"on_step": False, "on_epoch": True, "batch_size": len(batch)}

        total: Tensor | None = None
        for name, module in self.tasks.items():
            task = cast(Task, module)
            result = task.compute_loss(model_output, batch, stage)
            weighted = result.loss * task.weight
            total = weighted if total is None else total + weighted

            self.log(f"{stage}/{name}/loss", result.loss, **log_kwargs)
            for log_name, value in result.logs.items():
                key = f"{stage}/{name}/{log_name}"
                self._task_log_keys[stage].add(key)
                self.log(key, value, **log_kwargs)
            with torch.no_grad():
                for view, collection in self.metrics[stage].get(name, {}).items():
                    pair = task.metric_inputs(model_output, batch, stage, view=view)
                    if pair is not None:
                        collection.update(*pair)
                        # TorchMetrics wrappers can delegate updates without incrementing their own counters.
                        self._updated_views[stage].add((name, view))

        if total is None:
            raise ConfigError("TrainingModule requires at least one task.")
        self.log(f"{stage}/loss", total, prog_bar=stage is not Stage.TRAIN, **log_kwargs)
        return total

    def training_step(self, batch: Batch, batch_idx: int) -> Tensor:
        return self._shared_step(batch, Stage.TRAIN)

    def validation_step(self, batch: Batch, batch_idx: int) -> None:
        self._shared_step(batch, Stage.VAL)

    def test_step(self, batch: Batch, batch_idx: int) -> None:
        self._shared_step(batch, Stage.TEST)

    def _compute_epoch_metrics(self, stage: Stage) -> dict[str, Tensor | float]:
        values: dict[str, Tensor | float] = {}
        for task_name, views in self.metrics[stage].items():
            for view, collection in views.items():
                if (task_name, view) not in self._updated_views[stage]:
                    continue
                for alias, metric in collection.items(copy_state=False):
                    path = f"{stage}/{task_name}/{alias}"
                    result = metric.compute()
                    for key, value in _metric_scalars(path, result).items():
                        if key in values or key in self._task_log_keys[stage]:
                            raise ConfigError(f"Duplicate logged metric key '{key}'.")
                        values[key] = value
        return values

    def _log_epoch_metrics(self, stage: Stage) -> None:
        try:
            if self._trainer is not None and self.trainer.sanity_checking:
                return
            for key, value in self._compute_epoch_metrics(stage).items():
                self.log(key, value, prog_bar=False)
        finally:
            for task_name, view in self._updated_views[stage]:
                self.metrics[stage][task_name][view].reset()
            self._updated_views[stage].clear()
            self._task_log_keys[stage].clear()

    def on_train_epoch_end(self) -> None:
        self._log_epoch_metrics(Stage.TRAIN)

    def on_validation_epoch_end(self) -> None:
        self._log_epoch_metrics(Stage.VAL)

    def on_test_epoch_end(self) -> None:
        self._log_epoch_metrics(Stage.TEST)

    def configure_optimizers(self) -> Any:
        optimizer = self.optimizer_factory(self.parameters())
        if self.scheduler_factory is None:
            return optimizer
        return {"optimizer": optimizer, "lr_scheduler": self.scheduler_factory(optimizer)}
