"""Lightning orchestration for composite models, tasks, and per-stage MetricCollections."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, cast

import lightning
from torch import Tensor, nn
from torch.optim import Optimizer
from torch.optim.optimizer import ParamsT
from torchmetrics import Metric, MetricCollection

from mlfw.core import Batch, ConfigError, ModelOutput, Stage
from mlfw.tasks import Task


def _as_module_dict(modules: Mapping[str, nn.Module], *, label: str) -> nn.ModuleDict:
    for name in modules:
        if not name or "." in name or hasattr(nn.ModuleDict(), name):
            raise ConfigError(f"Invalid or reserved PyTorch {label} name {name!r}. Rename it.")
    return nn.ModuleDict(modules)


def _to_metric_collection(declared: MetricCollection | Mapping[str, Metric]) -> MetricCollection:
    if isinstance(declared, MetricCollection):
        return declared
    _as_module_dict(declared, label="metric")
    return MetricCollection(dict(declared))


class TrainingModule(lightning.LightningModule):
    """Computes weighted losses and independent per-stage MetricCollections."""

    def __init__(
        self,
        *,
        model: nn.Module,
        tasks: Mapping[str, Task],
        optimizer_factory: Callable[[ParamsT], Optimizer],
        scheduler_factory: Callable[[Optimizer], Any] | None = None,
        metrics: Mapping[str, MetricCollection | Mapping[str, Metric]] | None = None,
    ) -> None:
        super().__init__()
        if not tasks:
            raise ConfigError("TrainingModule requires at least one task.")
        self.model = model
        self.tasks = _as_module_dict(tasks, label="task")

        declared = dict(metrics or {})
        unknown_tasks = sorted(set(declared) - set(tasks))
        if unknown_tasks:
            raise ConfigError(
                f"Metrics declared for unknown task(s) {unknown_tasks}; tasks: {sorted(tasks)}.",
            )
        base_collections = {task: _to_metric_collection(task_metrics) for task, task_metrics in declared.items()}
        self.metrics: dict[Stage, dict[str, MetricCollection]] = {
            stage: {task: collection.clone() for task, collection in base_collections.items()} for stage in Stage
        }
        self._metric_modules = nn.ModuleList(
            collection for stage_map in self.metrics.values() for collection in stage_map.values()
        )

        self.optimizer_factory = optimizer_factory
        self.scheduler_factory = scheduler_factory

    def _shared_step(self, batch: Batch, stage: Stage) -> Tensor:
        model_output = cast(ModelOutput, self.model(batch.inputs))
        log_kwargs: dict[str, Any] = {"on_step": False, "on_epoch": True}
        if batch.size is not None:
            log_kwargs["batch_size"] = len(batch)

        total: Tensor | None = None
        for name, module in self.tasks.items():
            task = cast(Task, module)
            result = task.compute(model_output, batch, stage)
            weighted = result.loss * task.weight
            total = weighted if total is None else total + weighted

            self.log(f"{stage}/{name}/loss", result.loss, **log_kwargs)
            for metric_name, metric_value in result.metrics.items():
                self.log(f"{stage}/{name}/{metric_name}", metric_value, **log_kwargs)
            collection = self.metrics[stage].get(name)
            if collection:
                pair = task.metric_inputs(model_output, batch, stage)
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
        for task_name, collection in self.metrics[stage].items():
            if not collection:
                continue
            if sanity_checking:
                collection.reset()
                continue
            # copy_state=False avoids cloning shared gallery state across compute-group members.
            if all(metric.update_count == 0 for metric in collection.values(copy_state=False)):
                continue
            for metric_name, value in collection.compute().items():
                if isinstance(value, Tensor) and value.ndim > 0:
                    for index, item in enumerate(value.flatten()):
                        self.log(f"{stage}/{task_name}/{metric_name}_{index}", item, prog_bar=False)
                else:
                    self.log(f"{stage}/{task_name}/{metric_name}", value, prog_bar=False)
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
