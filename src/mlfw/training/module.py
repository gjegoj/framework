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


def _as_module_dict(modules: Mapping[str, nn.Module], *, label: str) -> nn.ModuleDict:
    for name in modules:
        if not name or "." in name or hasattr(nn.ModuleDict(), name):
            raise ConfigError(f"Invalid or reserved PyTorch {label} name {name!r}. Rename it.")
    return nn.ModuleDict(modules)


def _to_metric_collection(declared: MetricCollection | Mapping[str, Metric]) -> MetricCollection:
    if isinstance(declared, MetricCollection):
        for name, metric in declared.items(copy_state=False):
            if str(name) == "loss":
                raise ConfigError("Metric name 'loss' is reserved by TrainingModule.")
            if not isinstance(metric, Metric):
                raise ConfigError(f"Metric '{name}' must be a torchmetrics.Metric, got {type(metric).__name__}.")
        return declared
    for name, metric in declared.items():
        if name == "loss":
            raise ConfigError("Metric name 'loss' is reserved by TrainingModule.")
        if not isinstance(metric, Metric):
            raise ConfigError(f"Metric '{name}' must be a torchmetrics.Metric, got {type(metric).__name__}.")
    _as_module_dict(declared, label="metric")
    return MetricCollection(dict(declared))


def _to_metric_groups(task: Task, declared: TaskMetricGroups) -> dict[str | None, MetricCollection]:
    groups: dict[str | None, MetricCollection] = {}
    seen_names: set[str] = set()
    for view, group in declared.items():
        task.validate_metric_view(view)
        collection = _to_metric_collection(group)
        if not collection:
            continue
        names = [str(key) for key in collection]
        duplicates = sorted(seen_names.intersection(names))
        if duplicates:
            raise ConfigError(f"Duplicate metric name(s) {duplicates} across views for task '{task.name}'.")
        seen_names.update(names)
        groups[view] = collection
    return groups


def _expand_collection_metrics(collection: MetricCollection) -> list[tuple[str, Any]]:
    expanded: list[tuple[str, Any]] = []
    for metric_name, value in collection.compute().items():
        if isinstance(value, Tensor) and value.ndim > 0:
            for index, item in enumerate(value.flatten()):
                expanded.append((f"{metric_name}_{index}", item))
        else:
            expanded.append((str(metric_name), value))
    return expanded


class TrainingModule(lightning.LightningModule):
    """Computes weighted losses and independent per-stage MetricCollections grouped by task and metric view."""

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
        self.tasks = _as_module_dict(tasks, label="task")

        declared = dict(metrics or {})
        unknown_tasks = sorted(set(declared) - set(tasks))
        if unknown_tasks:
            raise ConfigError(
                f"Metrics declared for unknown task(s) {unknown_tasks}; tasks: {sorted(tasks)}.",
            )
        base_groups = {
            task_name: _to_metric_groups(tasks[task_name], task_metrics) for task_name, task_metrics in declared.items()
        }
        self.metrics: dict[Stage, dict[str, dict[str | None, MetricCollection]]] = {
            stage: {
                task_name: {view: collection.clone() for view, collection in view_map.items()}
                for task_name, view_map in base_groups.items()
            }
            for stage in Stage
        }
        self._metric_modules = nn.ModuleList(
            collection
            for stage_map in self.metrics.values()
            for view_map in stage_map.values()
            for collection in view_map.values()
        )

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
                self.log(f"{stage}/{name}/{log_name}", value, **log_kwargs)
            with torch.no_grad():
                for view, collection in self.metrics[stage].get(name, {}).items():
                    pair = task.metric_inputs(model_output, batch, stage, view=view)
                    if pair is not None:
                        collection.update(*pair)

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

    def _log_epoch_metrics(self, stage: Stage) -> None:
        sanity_checking = getattr(self, "_trainer", None) is not None and self.trainer.sanity_checking
        for task_name, view_map in self.metrics[stage].items():
            seen_keys: set[str] = {"loss"}
            for collection in view_map.values():
                if sanity_checking:
                    collection.reset()
                    continue
                # copy_state=False avoids cloning shared gallery state across compute-group members.
                if all(metric.update_count == 0 for metric in collection.values(copy_state=False)):
                    continue
                for key, item in _expand_collection_metrics(collection):
                    if key in seen_keys:
                        raise ConfigError(
                            f"Duplicate logged metric key '{stage}/{task_name}/{key}' for task '{task_name}'.",
                        )
                    seen_keys.add(key)
                    self.log(f"{stage}/{task_name}/{key}", item, prog_bar=False)
                collection.reset()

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
