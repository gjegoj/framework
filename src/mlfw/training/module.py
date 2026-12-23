"""Lightning orchestration for composite models, tasks, and per-stage MetricCollections."""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial
from typing import Any, cast

import lightning
from torch import Tensor, nn

from mlfw.core import Batch, CheckpointWeights, ConfigError, ModelOutput, Stage
from mlfw.tasks import Task
from mlfw.training.logger import publish_epoch
from mlfw.training.metrics import TaskMetricGroups, build_stage_metrics
from mlfw.training.optimization import (
    OptimizerFactory,
    SchedulerFactory,
    build_parameter_groups,
    training_duration,
)


class TrainingModule(lightning.LightningModule):
    """Compute weighted losses and track metrics independently for each stage, task and view.

    Only views updated by the training module during the current pass produce metrics.
    """

    def __init__(
        self,
        *,
        model: nn.Module,
        tasks: Mapping[str, Task],
        optimizer_factory: OptimizerFactory | None = None,
        scheduler_factory: SchedulerFactory | None = None,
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

        if optimizer_factory is not None:
            # Validate parameter ownership before training starts; groups are rebuilt live in configure_optimizers.
            build_parameter_groups(self.model, tasks)

        self.metrics = build_stage_metrics(tasks, metrics or {})
        # Keep the flat registration order for persistent TorchMetrics state in checkpoints.
        self._metric_modules = nn.ModuleList(
            collection for stage in self.metrics.values() for collection in stage.iter_collections()
        )
        self.optimizer_factory = optimizer_factory
        self.scheduler_factory = scheduler_factory

    def forward(self, inputs: Mapping[str, Any]) -> ModelOutput:
        """Run the wrapped model directly (used by Lightning summary profiling and inference)."""
        return cast(ModelOutput, self.model(inputs))

    def _shared_step(self, batch: Batch, stage: Stage) -> Tensor:
        model_output = self.forward(batch.inputs)
        log_kwargs: dict[str, Any] = {
            "on_step": False,
            "on_epoch": True,
            "batch_size": len(batch),
            "sync_dist": True,
        }

        metrics = self.metrics[stage]
        total: Tensor | None = None
        for name, module in self.tasks.items():
            task = cast(Task, module)
            result = task.compute_loss(model_output, batch, stage)
            weighted = result.loss * task.weight
            total = weighted if total is None else total + weighted

            self.log(f"{stage}/{name}/loss", result.loss, **log_kwargs)
            for log_name, value in result.logs.items():
                key = f"{stage}/{name}/{log_name}"
                metrics.record_log_key(key)
                self.log(key, value, **log_kwargs)
            metrics.update(name, task, model_output, batch)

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
        metrics = self.metrics[stage]
        try:
            if self._trainer is None or not self.trainer.sanity_checking:
                publish_epoch(self, stage, metrics.compute())
        finally:
            metrics.reset()

    def on_train_epoch_end(self) -> None:
        self._log_epoch_metrics(Stage.TRAIN)

    def on_validation_epoch_end(self) -> None:
        self._log_epoch_metrics(Stage.VAL)

    def on_test_epoch_end(self) -> None:
        self._log_epoch_metrics(Stage.TEST)

    def metric_directions(self) -> dict[str, bool | None]:
        """Return ``task/alias -> higher_is_better`` for declared metrics."""
        return self.metrics[Stage.TRAIN].metric_directions()

    def class_metric_keys(self) -> set[str]:
        """Return logged keys expanded from per-class metrics across stages."""
        return {key for stage_metrics in self.metrics.values() for key in stage_metrics.class_metric_keys()}

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        # Lightning skips callback on_save_checkpoint hooks when save_weights_only=True;
        # delegate to any callback implementing CheckpointWeights without pulling callback state into the file.
        if "callbacks" in checkpoint or self._trainer is None:
            return
        for callback in getattr(self._trainer, "callbacks", ()):
            if isinstance(callback, CheckpointWeights):
                if (state := callback.checkpoint_state_dict()) is not None:
                    checkpoint["state_dict"] = state
                return

    def configure_optimizers(self) -> Any:
        if self.optimizer_factory is None:
            raise ConfigError("TrainingModule requires an optimizer_factory for training.")
        tasks = {name: cast(Task, module) for name, module in self.tasks.items()}
        optimizer = self.optimizer_factory(build_parameter_groups(self.model, tasks))
        if self.scheduler_factory is None:
            return optimizer
        return {
            "optimizer": optimizer,
            "lr_scheduler": self.scheduler_factory(optimizer, partial(training_duration, self._trainer)),
        }
