"""Lightning orchestration for composite models and objectives."""

from collections.abc import Callable, Mapping
from typing import Any, cast

import lightning
from torch import Tensor, nn
from torch.optim import Optimizer
from torch.optim.optimizer import ParamsT
from torchmetrics import Metric

from mlfw.core import Batch, Stage
from mlfw.tasks import Objective


class TrainingModule(lightning.LightningModule):
    """Computes weighted losses and independent per-stage metrics."""

    def __init__(
        self,
        *,
        model: nn.Module,
        objectives: Mapping[str, Objective],
        metrics: Mapping[Stage, Mapping[str, Mapping[str, Metric]]],
        optimizer_factory: Callable[[ParamsT], Optimizer],
        scheduler_factory: Callable[[Optimizer], Any] | None = None,
        scheduler_interval: str = "epoch",
        scheduler_monitor: str | None = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.objectives = nn.ModuleDict(objectives)
        self._metric_modules = nn.ModuleDict(
            {
                f"stage_{stage.value}": nn.ModuleDict(
                    {task_name: nn.ModuleDict(task_metrics) for task_name, task_metrics in stage_metrics.items()},
                )
                for stage, stage_metrics in metrics.items()
            },
        )
        self.optimizer_factory = optimizer_factory
        self.scheduler_factory = scheduler_factory
        self.scheduler_interval = scheduler_interval
        self.scheduler_monitor = scheduler_monitor

    @property
    def metrics(self) -> dict[Stage, dict[str, dict[str, Metric]]]:
        """Expose metric groups by domain stage without shadowing Module.train."""
        modules = {
            stage: self._metric_modules[f"stage_{stage.value}"]
            for stage in Stage
            if f"stage_{stage.value}" in self._metric_modules
        }
        return cast(dict[Stage, dict[str, dict[str, Metric]]], modules)

    def _shared_step(self, batch: Batch, stage: Stage) -> Tensor:
        outputs = self.model(batch.inputs)
        total: Tensor | None = None
        for name, module in self.objectives.items():
            objective = cast(Objective, module)
            result = objective.compute(outputs, batch, stage)
            weighted_loss = result.loss * objective.weight
            total = weighted_loss if total is None else total + weighted_loss
            self.log(f"{stage}/{name}/loss", result.loss, on_step=False, on_epoch=True)
            if stage in self.metrics and name in self.metrics[stage]:
                for metric in self.metrics[stage][name].values():
                    metric.update(outputs[name], batch.targets[name])

        if total is None:
            raise ValueError("TrainingModule requires at least one objective.")
        self.log(f"{stage}/loss", total, prog_bar=stage is not Stage.TRAIN, on_step=False, on_epoch=True)
        return total

    def training_step(self, batch: Batch, batch_idx: int) -> Tensor:
        return self._shared_step(batch, Stage.TRAIN)

    def validation_step(self, batch: Batch, batch_idx: int) -> None:
        self._shared_step(batch, Stage.VAL)

    def test_step(self, batch: Batch, batch_idx: int) -> None:
        self._shared_step(batch, Stage.TEST)

    def _log_epoch_metrics(self, stage: Stage) -> None:
        if stage not in self.metrics:
            return
        for task_name, task_metrics in self.metrics[stage].items():
            for metric_name, metric in task_metrics.items():
                self.log(f"{stage}/{task_name}/{metric_name}", metric.compute(), prog_bar=False)
                metric.reset()

    def on_train_epoch_end(self) -> None:
        self._log_epoch_metrics(Stage.TRAIN)

    def on_validation_epoch_end(self) -> None:
        self._log_epoch_metrics(Stage.VAL)

    def on_test_epoch_end(self) -> None:
        self._log_epoch_metrics(Stage.TEST)

    def configure_optimizers(self) -> Any:
        optimizer = self.optimizer_factory(self.parameters())
        if self.scheduler_factory is None:
            return {"optimizer": optimizer}

        scheduler_config: dict[str, Any] = {
            "scheduler": self.scheduler_factory(optimizer),
            "interval": self.scheduler_interval,
        }
        if self.scheduler_monitor is not None:
            scheduler_config["monitor"] = self.scheduler_monitor
        return {"optimizer": optimizer, "lr_scheduler": scheduler_config}
