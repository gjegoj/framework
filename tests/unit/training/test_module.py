"""Tests for Lightning training orchestration."""

from collections.abc import Mapping
from typing import cast
from unittest.mock import patch

import torch
from torch import nn
from torchmetrics import Metric

from mlfw.core import BackboneOutput, Batch, Stage, TargetInfo
from mlfw.tasks import Objective, ObjectiveResult
from mlfw.training import TrainingModule


class _ConstantObjective(Objective):
    def __init__(self, name: str, weight: float, value: float) -> None:
        super().__init__(name=name, weight=weight)
        self.value = value
        self.loss = nn.Identity()

    def out_features(self, target: TargetInfo) -> int:
        return 1

    def compute(
        self,
        model_outputs: Mapping[str, torch.Tensor],
        batch: Batch,
        stage: Stage,
        features: BackboneOutput | None = None,
    ) -> ObjectiveResult:
        prediction = model_outputs[self.name]
        return ObjectiveResult(loss=self.loss(prediction.sum() * 0.0 + self.value))


class _RecordingMetric(Metric):
    full_state_update = False
    updates: torch.Tensor

    def __init__(self) -> None:
        super().__init__()
        self.add_state("updates", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, predictions: torch.Tensor, targets: torch.Tensor) -> None:
        self.updates = self.updates + 1

    def compute(self) -> torch.Tensor:
        return self.updates.to(torch.float32)


class _TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(2, 1)

    def forward(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        value = self.linear(inputs["image"])
        return {"first": value, "second": value}


def _module(metrics: Mapping[Stage, Mapping[str, Mapping[str, Metric]]] | None = None) -> TrainingModule:
    return TrainingModule(
        model=_TinyModel(),
        objectives={"first": _ConstantObjective("first", 1.0, 2.0), "second": _ConstantObjective("second", 0.0, 100.0)},
        metrics=metrics or {},
        optimizer_factory=lambda params: torch.optim.SGD(params, lr=0.1),
    )


def _batch() -> Batch:
    return Batch(inputs={"image": torch.ones(2, 2)}, targets={"first": torch.zeros(2), "second": torch.zeros(2)})


def _updates(module: TrainingModule, stage: Stage) -> float:
    metric = cast(_RecordingMetric, module.metrics[stage]["first"]["accuracy"])
    return metric.updates.item()


def test_training_step_computes_differentiable_weighted_loss_and_owns_children() -> None:
    module = _module()

    loss = module.training_step(_batch(), 0)
    loss.backward()

    assert torch.allclose(loss, torch.tensor(2.0))
    assert loss.isfinite()
    assert cast(_TinyModel, module.model).linear.weight.grad is not None
    assert "objectives.first" in dict(module.named_modules())
    assert "objectives.first.loss" in dict(module.named_modules())


def test_stage_steps_update_only_their_own_metrics_and_epoch_end_logs_and_resets() -> None:
    metrics = {stage: {"first": {"accuracy": _RecordingMetric()}} for stage in Stage}
    module = _module(metrics)

    module.training_step(_batch(), 0)
    module.validation_step(_batch(), 0)
    module.test_step(_batch(), 0)

    assert _updates(module, Stage.TRAIN) == 1
    assert _updates(module, Stage.VAL) == 1
    assert _updates(module, Stage.TEST) == 1

    with patch.object(module, "log") as log:
        module.on_validation_epoch_end()
    assert _updates(module, Stage.TRAIN) == 1
    assert _updates(module, Stage.VAL) == 0
    assert _updates(module, Stage.TEST) == 1
    assert log.call_args.args[0] == "val/first/accuracy"
    assert log.call_args.args[1].item() == 1.0

    with patch.object(module, "log") as log:
        module.on_test_epoch_end()
    assert log.call_args.args[0] == "test/first/accuracy"
    assert log.call_args.args[1].item() == 1.0


def test_configure_optimizers_uses_native_optimizer_and_scheduler() -> None:
    def scheduler_factory(optimizer: torch.optim.Optimizer) -> torch.optim.lr_scheduler.StepLR:
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)

    module = TrainingModule(
        model=_TinyModel(),
        objectives={"first": _ConstantObjective("first", 1.0, 2.0)},
        metrics={},
        optimizer_factory=lambda params: torch.optim.SGD(params, lr=0.1),
        scheduler_factory=scheduler_factory,
        scheduler_interval="step",
        scheduler_monitor="val/loss",
    )

    config = module.configure_optimizers()

    assert isinstance(config["optimizer"], torch.optim.SGD)
    assert isinstance(config["lr_scheduler"]["scheduler"], torch.optim.lr_scheduler.StepLR)
    assert config["lr_scheduler"]["interval"] == "step"
    assert config["lr_scheduler"]["monitor"] == "val/loss"
