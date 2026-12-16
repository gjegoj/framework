"""Tests for Lightning training orchestration."""

from collections.abc import Mapping
from typing import cast
from unittest.mock import patch

import pytest
import torch
from torch import nn
from torchmetrics import MeanAbsoluteError, Metric

from mlfw.core import Batch, ConfigError, Layout, ModelOutput, Stage, TargetInfo, TensorInfo
from mlfw.tasks import MetricLearningTask, Task, TaskResult
from mlfw.training import TaskMetricGroups, TrainingModule


class _ConstantTask(Task):
    def __init__(
        self,
        name: str,
        weight: float,
        value: float,
        *,
        extra_logs: dict[str, float] | None = None,
    ) -> None:
        super().__init__(TargetInfo(name), weight=weight)
        self.value = value
        self.extra_logs = extra_logs or {}
        self.seen_outputs: list[ModelOutput] = []
        self.set_loss(nn.Identity())

    @property
    def output_info(self) -> TensorInfo:
        return TensorInfo(layout=Layout.GLOBAL, channels=1)

    def compute_loss(
        self,
        model_output: ModelOutput,
        batch: Batch,
        stage: Stage,
    ) -> TaskResult:
        self.seen_outputs.append(model_output)
        prediction = model_output.outputs[self.name]
        return TaskResult(
            loss=self.require_loss()(prediction.sum() * 0.0 + self.value),
            logs=dict(self.extra_logs),
        )

    def predict(self, output: torch.Tensor) -> torch.Tensor:
        return output


class _MappingMetric(Metric):
    full_state_update = False
    updates: torch.Tensor

    def __init__(self) -> None:
        super().__init__()
        self.add_state("updates", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, predictions: torch.Tensor, targets: torch.Tensor) -> None:
        self.updates = self.updates + 1

    def compute(self) -> dict[str, torch.Tensor]:
        return {"a": self.updates.to(torch.float32), "b": self.updates.to(torch.float32) * 2.0}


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

    def forward(self, inputs: dict[str, torch.Tensor]) -> ModelOutput:
        value = self.linear(inputs["image"])
        return ModelOutput(
            outputs={"first": value, "second": value},
            features={"embedding": inputs["image"]},
            head_features={"first": {"hidden": value}},
        )


def _module(metrics: Mapping[str, TaskMetricGroups] | None = None) -> TrainingModule:
    return TrainingModule(
        model=_TinyModel(),
        tasks={"first": _ConstantTask("first", 1.0, 2.0), "second": _ConstantTask("second", 0.0, 100.0)},
        metrics=metrics,
        optimizer_factory=lambda params: torch.optim.SGD(params, lr=0.1),
    )


def _batch() -> Batch:
    return Batch(
        inputs={"image": torch.ones(2, 2)}, size=2, targets={"first": torch.zeros(2), "second": torch.zeros(2)}
    )


def _updates(module: TrainingModule, stage: Stage) -> float:
    metric = cast(_RecordingMetric, module.metrics[stage]["first"][None]["accuracy"])
    return metric.updates.item()


def test_training_step_computes_differentiable_weighted_loss_and_owns_children() -> None:
    module = _module()

    loss = module.training_step(_batch(), 0)
    loss.backward()

    assert torch.allclose(loss, torch.tensor(2.0))
    assert loss.isfinite()
    assert cast(_TinyModel, module.model).linear.weight.grad is not None
    assert "tasks.first" in dict(module.named_modules())
    assert "tasks.first.loss" in dict(module.named_modules())


def test_training_uses_task_predictions_without_tracking_metric_gradients() -> None:
    class ProbabilityTask(_ConstantTask):
        def predict(self, output: torch.Tensor) -> torch.Tensor:
            assert not torch.is_grad_enabled()
            return output.squeeze(1).sigmoid()

    task = ProbabilityTask("first", 1.0, 2.0)
    model = _TinyModel()
    nn.init.zeros_(model.linear.weight)
    nn.init.zeros_(model.linear.bias)
    module = TrainingModule(
        model=model,
        tasks={"first": task},
        optimizer_factory=lambda params: torch.optim.SGD(params, lr=0.1),
        metrics={"first": {None: {"mae": MeanAbsoluteError()}}},
    )
    with patch.object(module, "log"):
        loss = module.training_step(_batch(), 0)
    assert loss.requires_grad
    assert module.metrics[Stage.TRAIN]["first"][None]["mae"].compute().item() == 0.5


def test_stage_steps_update_only_their_own_metrics_and_epoch_end_logs_and_resets() -> None:
    module = _module({"first": {None: {"accuracy": _RecordingMetric()}}})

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
    def scheduler_factory(optimizer: torch.optim.Optimizer) -> dict[str, object]:
        return {
            "scheduler": torch.optim.lr_scheduler.StepLR(optimizer, step_size=1),
            "interval": "step",
            "monitor": "val/loss",
        }

    module = TrainingModule(
        model=_TinyModel(),
        tasks={"first": _ConstantTask("first", 1.0, 2.0)},
        optimizer_factory=lambda params: torch.optim.SGD(params, lr=0.1),
        scheduler_factory=scheduler_factory,
    )

    config = module.configure_optimizers()

    assert isinstance(config["optimizer"], torch.optim.SGD)
    assert isinstance(config["lr_scheduler"]["scheduler"], torch.optim.lr_scheduler.StepLR)
    assert config["lr_scheduler"]["interval"] == "step"
    assert config["lr_scheduler"]["monitor"] == "val/loss"

    plain_module = TrainingModule(
        model=_TinyModel(),
        tasks={"first": _ConstantTask("first", 1.0, 2.0)},
        optimizer_factory=lambda params: torch.optim.SGD(params, lr=0.1),
    )
    assert isinstance(plain_module.configure_optimizers(), torch.optim.SGD)


def test_training_module_forwards_backbone_features_logs_task_metrics_and_batch_size() -> None:
    task = _ConstantTask("first", 1.0, 2.0, extra_logs={"margin": 0.5})
    module = TrainingModule(
        model=_TinyModel(),
        tasks={"first": task},
        metrics={"first": {None: {"breakdown": _MappingMetric()}}},
        optimizer_factory=lambda params: torch.optim.SGD(params, lr=0.1),
    )

    with patch.object(module, "log") as log:
        module.validation_step(_batch(), 0)
        module.on_validation_epoch_end()

    assert len(task.seen_outputs) == 1
    assert task.seen_outputs[0].features["embedding"].shape == (2, 2)
    assert task.seen_outputs[0].head_features["first"]["hidden"] is task.seen_outputs[0].outputs["first"]

    logged = {call.args[0]: call for call in log.call_args_list}
    assert "val/first/margin" in logged
    assert logged["val/first/margin"].args[1] == 0.5
    assert logged["val/loss"].kwargs["batch_size"] == 2
    assert logged["val/first/a"].args[1].item() == 1.0
    assert logged["val/first/b"].args[1].item() == 2.0


def test_training_module_logs_vector_metrics_per_output_index() -> None:
    class _VectorMetric(Metric):
        full_state_update = False

        def update(self, predictions: torch.Tensor, targets: torch.Tensor) -> None:
            return None

        def compute(self) -> torch.Tensor:
            return torch.tensor([1.5, 2.5])

    module = _module({"first": {None: {"mse": _VectorMetric()}}})
    with patch.object(module, "log") as log:
        module.validation_step(_batch(), 0)
        module.on_validation_epoch_end()

    logged = {call.args[0]: call.args[1] for call in log.call_args_list}
    assert logged["val/first/mse_0"].item() == 1.5
    assert logged["val/first/mse_1"].item() == 2.5


@pytest.mark.parametrize("names", [("first",), ("first", "second")])
def test_training_requires_at_least_one_positive_task_weight(names: tuple[str, ...]) -> None:
    with pytest.raises(ConfigError, match="positive weight"):
        TrainingModule(
            model=_TinyModel(),
            tasks={name: _ConstantTask(name, weight=0.0, value=1.0) for name in names},
            optimizer_factory=lambda params: torch.optim.SGD(params, lr=0.1),
        )


def test_training_rejects_unconfigured_loss_before_optimizer_setup() -> None:
    task = MetricLearningTask(TargetInfo("identity", classes=("a", "b")), embedding_dim=2)
    with pytest.raises(ConfigError, match=r"identity.*set_loss"):
        TrainingModule(
            model=_TinyModel(),
            tasks={"identity": task},
            optimizer_factory=lambda params: torch.optim.SGD(params, lr=0.1),
        )


def test_training_module_rejects_empty_tasks_unknown_metric_tasks_and_reserved_names() -> None:
    with pytest.raises(ConfigError, match="at least one task"):
        TrainingModule(
            model=_TinyModel(),
            tasks={},
            metrics={},
            optimizer_factory=lambda params: torch.optim.SGD(params, lr=0.1),
        )

    with pytest.raises(ConfigError, match="unknown task"):
        TrainingModule(
            model=_TinyModel(),
            tasks={"first": _ConstantTask("first", 1.0, 1.0)},
            metrics={"ghost": {None: {"accuracy": _RecordingMetric()}}},
            optimizer_factory=lambda params: torch.optim.SGD(params, lr=0.1),
        )

    with pytest.raises(ConfigError, match="type"):
        TrainingModule(
            model=_TinyModel(),
            tasks={"type": _ConstantTask("type", 1.0, 1.0)},
            metrics={},
            optimizer_factory=lambda params: torch.optim.SGD(params, lr=0.1),
        )

    with pytest.raises(ConfigError, match="eval"):
        TrainingModule(
            model=_TinyModel(),
            tasks={"first": _ConstantTask("first", 1.0, 1.0)},
            metrics={"first": {None: {"eval": _RecordingMetric()}}},
            optimizer_factory=lambda params: torch.optim.SGD(params, lr=0.1),
        )

    with pytest.raises(ConfigError, match="reserved"):
        TrainingModule(
            model=_TinyModel(),
            tasks={"first": _ConstantTask("first", 1.0, 1.0)},
            metrics={"first": {None: {"loss": _RecordingMetric()}}},
            optimizer_factory=lambda params: torch.optim.SGD(params, lr=0.1),
        )

    with pytest.raises(ConfigError, match=r"torchmetrics\.Metric"):
        TrainingModule(
            model=_TinyModel(),
            tasks={"first": _ConstantTask("first", 1.0, 1.0)},
            metrics={"first": {None: {"bad": nn.Linear(1, 1)}}},  # type: ignore[dict-item]
            optimizer_factory=lambda params: torch.optim.SGD(params, lr=0.1),
        )


def test_training_module_routes_metric_views_once_per_group_and_validates_invariants() -> None:
    class _MultiViewTask(_ConstantTask):
        metric_views = ("bins",)

        def __init__(self) -> None:
            super().__init__("first", 1.0, 1.0)
            self.calls: list[str | None] = []

        def _metric_inputs(
            self,
            model_output: ModelOutput,
            batch: Batch,
            stage: Stage,
            *,
            view: str | None,
        ) -> tuple[torch.Tensor, torch.Tensor] | None:
            self.calls.append(view)
            return model_output.outputs[self.name], batch.targets[self.name]

    task = _MultiViewTask()
    module = TrainingModule(
        model=_TinyModel(),
        tasks={"first": task},
        metrics={
            "first": {
                None: {"mae": _RecordingMetric()},
                "bins": {"acc": _RecordingMetric(), "top2": _RecordingMetric()},
            },
        },
        optimizer_factory=lambda params: torch.optim.SGD(params, lr=0.1),
    )

    with patch.object(module, "log") as log:
        module.validation_step(_batch(), 0)
        module.on_validation_epoch_end()

    # One metric_inputs call per view group even though "bins" has two metrics.
    assert task.calls == [None, "bins"]
    logged = {call.args[0]: call.args[1] for call in log.call_args_list}
    assert logged["val/first/mae"].item() == 1.0
    assert logged["val/first/acc"].item() == 1.0
    assert logged["val/first/top2"].item() == 1.0

    with pytest.raises(ConfigError, match="metric view"):
        TrainingModule(
            model=_TinyModel(),
            tasks={"first": _MultiViewTask()},
            metrics={"first": {"unknown": {"acc": _RecordingMetric()}}},
            optimizer_factory=lambda params: torch.optim.SGD(params, lr=0.1),
        )

    with pytest.raises(ConfigError, match="Duplicate metric name"):
        TrainingModule(
            model=_TinyModel(),
            tasks={"first": _MultiViewTask()},
            metrics={
                "first": {
                    None: {"score": _RecordingMetric()},
                    "bins": {"score": _RecordingMetric()},
                },
            },
            optimizer_factory=lambda params: torch.optim.SGD(params, lr=0.1),
        )

    class _NamedVectorMetric(Metric):
        full_state_update = False

        def update(self, predictions: torch.Tensor, targets: torch.Tensor) -> None:
            return None

        def compute(self) -> torch.Tensor:
            return torch.tensor([1.0, 2.0])

    colliding = TrainingModule(
        model=_TinyModel(),
        tasks={"first": _MultiViewTask()},
        metrics={
            "first": {
                None: {"mae": _NamedVectorMetric()},
                "bins": {"mae_0": _RecordingMetric()},
            },
        },
        optimizer_factory=lambda params: torch.optim.SGD(params, lr=0.1),
    )
    colliding.validation_step(_batch(), 0)
    with pytest.raises(ConfigError, match="Duplicate logged metric key 'val/first/mae_0'"):
        colliding.on_validation_epoch_end()
