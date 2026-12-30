"""Lightning orchestration for composite models, tasks, and per-stage MetricCollections."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from functools import partial
from typing import Any, cast

import lightning
from lightning.pytorch.trainer.states import TrainerFn
from torch import Tensor, nn

from mlfw.core import Batch, CheckpointWeights, ConfigError, ModelOutput, Stage
from mlfw.tasks import Task
from mlfw.training.distillation import Distillation
from mlfw.training.logger import publish_epoch
from mlfw.training.metrics import TaskMetricGroups, build_stage_metrics
from mlfw.training.optimization import (
    OptimizerFactory,
    SchedulerFactory,
    build_parameter_groups,
    training_duration,
)

log = logging.getLogger(__name__)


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
        train_metrics: bool = True,
        distillation: Distillation | None = None,
    ) -> None:
        super().__init__()
        self._has_weighted_tasks = any(task.weight > 0 for task in tasks.values())
        if distillation is None:
            if optimizer_factory is not None and not self._has_weighted_tasks:
                raise ConfigError("TrainingModule requires at least one task with positive weight or distillation.")
            if not tasks:
                raise ConfigError("Evaluation requires at least one task with a loss or metrics.")
        elif "distillation" in tasks:
            raise ConfigError("Task name 'distillation' is reserved for distillation logs.")
        for task in tasks.values():
            task.require_loss()
        self.model = model
        try:
            self.tasks = nn.ModuleDict(tasks)
        except KeyError as exc:
            raise ConfigError(f"Invalid task name: {exc}") from exc
        self.distillation = distillation

        self.optimizer_factory = optimizer_factory
        self.scheduler_factory = scheduler_factory
        if optimizer_factory is not None:
            # Validate parameter ownership before training starts; groups are rebuilt live in configure_optimizers.
            self._parameter_groups()

        self.train_metrics = train_metrics
        self.metrics = build_stage_metrics(tasks, metrics or {})
        # Keep the flat registration order for persistent TorchMetrics state in checkpoints.
        self._metric_modules = nn.ModuleList(
            collection for stage in self.metrics.values() for collection in stage.iter_collections()
        )

    def forward(self, inputs: Mapping[str, Any]) -> ModelOutput:
        """Run the wrapped model directly (used by Lightning summary profiling and inference)."""
        return cast(ModelOutput, self.model(inputs))

    def _step_log_kwargs(self, batch: Batch) -> dict[str, Any]:
        return {
            "on_step": False,
            "on_epoch": True,
            "batch_size": len(batch),
            "sync_dist": True,
        }

    def _step_tasks(
        self,
        model_output: ModelOutput,
        batch: Batch,
        stage: Stage,
        log_kwargs: Mapping[str, Any],
    ) -> Tensor | None:
        metrics = self.metrics[stage]
        source_groups = metrics.group_batch_sources(batch)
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
            if stage is not Stage.TRAIN or self.train_metrics:
                metrics.update(name, task, model_output, batch, source_groups=source_groups)
        return total

    def training_step(self, batch: Batch, batch_idx: int) -> Tensor:
        model_output = self.forward(batch.inputs)
        log_kwargs = self._step_log_kwargs(batch)
        total = self._step_tasks(model_output, batch, Stage.TRAIN, log_kwargs)
        if self.distillation is not None:
            result = self.distillation(model_output, batch.inputs)
            total = result.loss if total is None else total + result.loss
            self.log("train/distillation/loss", result.loss, **log_kwargs)
            for name, value in result.logs.items():
                self.log(f"train/distillation/{name}", value, **log_kwargs)
        assert total is not None
        self.log("train/loss", total, prog_bar=False, **log_kwargs)
        return total

    def _eval_step(self, batch: Batch, stage: Stage) -> None:
        if not self.tasks:
            return
        model_output = self.forward(batch.inputs)
        log_kwargs = self._step_log_kwargs(batch)
        total = self._step_tasks(model_output, batch, stage, log_kwargs)
        if self._has_weighted_tasks:
            assert total is not None
            self.log(f"{stage}/loss", total, prog_bar=True, **log_kwargs)

    def validation_step(self, batch: Batch, batch_idx: int) -> None:
        self._eval_step(batch, Stage.VAL)

    def test_step(self, batch: Batch, batch_idx: int) -> None:
        self._eval_step(batch, Stage.TEST)

    def teardown(self, stage: str) -> None:
        if stage == TrainerFn.FITTING and self.distillation is not None:
            self.distillation.teardown()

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

    def on_test_start(self) -> None:
        datamodule = getattr(self._trainer, "datamodule", None) if self._trainer is not None else None
        get_sources = getattr(datamodule, "split_sources", None)
        sources = tuple(get_sources(Stage.TEST)) if callable(get_sources) else ()
        if len(sources) > 1 and self._trainer is not None and self._trainer.world_size > 1:
            log.warning(
                "Disabling per-source test metrics under distributed evaluation (world_size=%d); "
                "overall test metrics remain active.",
                self._trainer.world_size,
            )
            sources = ()
        self.metrics[Stage.TEST].set_sources(sources)

    def on_test_epoch_end(self) -> None:
        self._log_epoch_metrics(Stage.TEST)

    def metric_directions(self) -> dict[str, bool | None]:
        """Return ``task/alias -> higher_is_better`` for declared metrics."""
        return self.metrics[Stage.TRAIN].metric_directions()

    def class_metric_keys(self) -> set[str]:
        """Return logged keys expanded from per-class metrics across stages."""
        return {key for stage_metrics in self.metrics.values() for key in stage_metrics.class_metric_keys()}

    def hidden_metric_keys(self, *, show_per_class: bool = False) -> set[str]:
        """Return logged keys hidden from headline tables and summaries."""
        hidden = self.metrics[Stage.TEST].source_metric_keys()
        if not show_per_class:
            hidden |= self.class_metric_keys()
        return hidden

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

    def _parameter_groups(self) -> list[dict[str, Any]]:
        tasks = {name: cast(Task, module) for name, module in self.tasks.items()}
        extra_modules = (self.distillation,) if self.distillation is not None else ()
        return build_parameter_groups(self.model, tasks, extra_modules=extra_modules)

    def configure_optimizers(self) -> Any:
        if self.optimizer_factory is None:
            raise ConfigError("TrainingModule requires an optimizer_factory for training.")
        optimizer = self.optimizer_factory(self._parameter_groups())
        if self.scheduler_factory is None:
            return optimizer
        return {
            "optimizer": optimizer,
            "lr_scheduler": self.scheduler_factory(optimizer, partial(training_duration, self._trainer)),
        }
