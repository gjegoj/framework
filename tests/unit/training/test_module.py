"""Tests for Lightning training orchestration."""

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import cast
from unittest.mock import PropertyMock, patch

import pytest
import torch
from torch import nn
from torchmetrics import MeanAbsoluteError, Metric, MetricCollection
from torchmetrics.classification import (
    BinaryAccuracy,
    MulticlassAccuracy,
    MulticlassConfusionMatrix,
    MulticlassF1Score,
    MulticlassPrecisionRecallCurve,
    MulticlassROC,
)
from torchmetrics.wrappers import BootStrapper, ClasswiseWrapper

from mlfw.core import Batch, ConfigError, Curve, Layout, Matrix, ModelOutput, Stage, TargetInfo, TensorInfo
from mlfw.losses import CompositeLoss
from mlfw.tasks import BinnedRegressionTask, ClassificationTask, MetricInputs, MetricLearningTask, Task, TaskResult
from mlfw.training import TaskMetricGroups, TrackerLogger, TrainingModule
from unit.pipeline.test_tracking import RecordingTracker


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
        super().__init__(compute_with_cache=False)
        self.computations = 0
        self.add_state("updates", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, predictions: torch.Tensor, targets: torch.Tensor) -> None:
        self.updates = self.updates + 1

    def compute(self) -> dict[str, torch.Tensor]:
        self.computations += 1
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


def _validate_predictions(module: TrainingModule, predictions: torch.Tensor, targets: torch.Tensor) -> None:
    batch = Batch(inputs={"image": predictions}, size=len(targets), targets={"first": targets})
    with patch.object(module.model, "linear", nn.Identity()), patch.object(module, "log"):
        module.validation_step(batch, 0)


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
    def scheduler_factory(optimizer: torch.optim.Optimizer, _duration: object) -> dict[str, object]:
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
    assert logged["val/first/margin"].kwargs["sync_dist"] is True
    assert logged["val/first/loss"].kwargs["sync_dist"] is True
    assert logged["val/loss"].kwargs["batch_size"] == 2
    assert logged["val/loss"].kwargs["sync_dist"] is True
    assert logged["val/first/breakdown/a"].args[1].item() == 1.0
    assert logged["val/first/breakdown/b"].args[1].item() == 2.0
    metric = module.metrics[Stage.VAL]["first"][None]["breakdown"]
    assert metric.computations == 1
    assert metric.update_count == 0


def test_prebuilt_collection_starts_fresh_and_keeps_public_names_and_independent_counts() -> None:
    declared = MetricCollection(
        {"low": BinaryAccuracy(threshold=0.5), "high": BinaryAccuracy(threshold=0.8)}, prefix="cam_", postfix="_a"
    )
    first = torch.tensor([0.1, 0.9]), torch.tensor([0, 1])
    second = torch.tensor([0.6, 0.7]), torch.tensor([1, 1])
    declared.update(*first)
    module = _module({"first": {None: declared}})

    combined = torch.tensor([0.1, 0.9, 0.6, 0.7]), torch.tensor([0, 1, 1, 1])
    for batches, high in [([second], 0.0), ([first, second], 0.5), ([combined], 0.5)]:
        for preds, targets in batches:
            _validate_predictions(module, preds, targets)
        with patch.object(module, "log") as log:
            module.on_validation_epoch_end()
        assert {call.args[0]: call.args[1].item() for call in log.call_args_list} == {
            "val/first/cam_low_a": 1.0,
            "val/first/cam_high_a": high,
        }
    assert declared["cam_high_a"].update_count == 1
    assert declared["cam_high_a"].compute().item() == 1.0


@pytest.mark.parametrize("with_accuracy", [False, True])
def test_bootstrap_logs_both_fields_when_its_view_receives_predictions(with_accuracy: bool) -> None:
    metrics: dict[str, Metric] = {
        "ci": BootStrapper(MulticlassAccuracy(2, average="micro"), num_bootstraps=8, sampling_strategy="multinomial")
    }
    if with_accuracy:
        metrics["accuracy"] = MulticlassAccuracy(2, average="micro")
    module = _module({"first": {None: metrics}})
    _validate_predictions(module, torch.eye(2), torch.tensor([0, 1]))
    with patch.object(module, "log") as log:
        module.on_validation_epoch_end()
    expected = {"val/first/ci/mean": 1.0, "val/first/ci/std": 0.0}
    if with_accuracy:
        expected["val/first/accuracy"] = 1.0
    assert {call.args[0]: call.args[1].item() for call in log.call_args_list} == expected


def test_skipped_view_does_not_report_classwise_zeros() -> None:
    metric = ClasswiseWrapper(MulticlassF1Score(2, average=None), labels=["cat", "dog"])
    module = _module({"first": {None: {"f1": metric}}})
    batch = Batch(inputs={"image": torch.eye(2)}, size=2, targets={"second": torch.tensor([0, 1])})
    with patch.object(module, "log") as log:
        module.training_step(batch, 0)
        log.reset_mock()
        module.on_train_epoch_end()
    log.assert_not_called()


def test_validation_logs_only_fields_returned_in_the_current_pass() -> None:
    class Report(_MappingMetric):
        def compute(self) -> dict[str, torch.Tensor]:
            fields = {"count": self.updates.float()}
            if self.updates > 1:
                fields["score"] = torch.tensor(0.75)
            return fields

    module = _module({"first": {None: {"report": Report()}}})
    for batches, expected in [
        (2, {"val/first/report/count": 2.0, "val/first/report/score": 0.75}),
        (1, {"val/first/report/count": 1.0}),
    ]:
        with patch.object(module, "log") as log:
            for index in range(batches):
                module.validation_step(_batch(), index)
            log.reset_mock()
            module.on_validation_epoch_end()
        assert {call.args[0]: call.args[1].item() for call in log.call_args_list} == expected


def test_binned_regression_scores_exact_values_and_nearest_bins_from_the_same_logits() -> None:
    task = BinnedRegressionTask(TargetInfo("first", num_outputs=1, value_range=(0, 20)), num_bins=3)
    task.set_loss()
    model = _TinyModel()
    logits = torch.tensor([[0.6, 0.3, 0.1], [0.1, 0.4, 0.5]]).log()
    model.linear = nn.Linear(2, 3, bias=False)
    model.linear.weight = nn.Parameter(logits.T)
    module = TrainingModule(
        model=model,
        tasks={"first": task},
        optimizer_factory=lambda params: torch.optim.SGD(params, lr=0.1),
        metrics={
            "first": {None: {"mae": MeanAbsoluteError()}, "bins": {"accuracy": MulticlassAccuracy(3, average="micro")}}
        },
    )
    batch = Batch(inputs={"image": torch.eye(2)}, targets={"first": torch.tensor([4.0, 13.0])}, size=2)
    with patch.object(module, "log") as log:
        module.validation_step(batch, 0)
        module.on_validation_epoch_end()
    logged = {call.args[0]: call.args[1].item() for call in log.call_args_list}
    assert logged["val/first/mae"] == pytest.approx(1.0)
    assert logged["val/first/accuracy"] == 0.5


def test_per_class_f1_keeps_every_class_at_top_three() -> None:
    module = _module({"first": {None: {"f1_top3": MulticlassF1Score(4, average="none", top_k=3)}}})
    scores = torch.tensor([[0.6, 0.2, 0.15, 0.05], [0.5, 0.3, 0.2, 0.0], [0.1, 0.2, 0.3, 0.4]])
    _validate_predictions(module, scores, torch.tensor([0, 1, 2]))
    with patch.object(module, "log") as log:
        module.on_validation_epoch_end()
    assert {call.args[0]: call.args[1].item() for call in log.call_args_list} == {
        "val/first/f1_top3_0": 1.0,
        "val/first/f1_top3_1": 1.0,
        "val/first/f1_top3_2": 1.0,
        "val/first/f1_top3_3": 0.0,
    }


@pytest.mark.parametrize(
    ("metric", "message"),
    [(MulticlassConfusionMatrix(4), "4, 4"), (MulticlassPrecisionRecallCurve(4), "tuple"), (MulticlassROC(4), "tuple")],
)
def test_structured_results_need_tracking_before_any_scalar_is_logged(metric: Metric, message: str) -> None:
    module = _module({"first": {None: {"report": metric}}})
    _validate_predictions(module, torch.eye(4), torch.arange(4))
    with (
        patch.object(module, "log") as log,
        pytest.raises(ConfigError, match=rf"val/first/report.*{message}.*tracking"),
    ):
        module.on_validation_epoch_end()
    log.assert_not_called()


@pytest.mark.parametrize("result", [{}, {"score": torch.ones(2)}, torch.empty(0), True])
def test_invalid_project_metric_result_names_the_metric(result: object) -> None:
    class ProjectMetric(Metric):
        def update(self, predictions: torch.Tensor, targets: torch.Tensor) -> None:
            pass

        def compute(self) -> object:
            return result

    module = _module({"first": {None: {"project": ProjectMetric()}}})
    _validate_predictions(module, torch.eye(2), torch.arange(2))
    with patch.object(module, "log"), pytest.raises(ConfigError, match="val/first/project"):
        module.on_validation_epoch_end()


def test_metric_cannot_overwrite_a_composite_loss_term() -> None:
    task = ClassificationTask(TargetInfo("first", classes=("a", "b")))
    task.set_loss(CompositeLoss({"ce": nn.CrossEntropyLoss()}))
    model = _TinyModel()
    model.linear = nn.Linear(2, 2)
    module = TrainingModule(
        model=model,
        tasks={"first": task},
        metrics={"first": {None: {"loss_ce": MulticlassAccuracy(2)}}},
        optimizer_factory=lambda params: torch.optim.SGD(params, lr=0.1),
    )
    batch = Batch(inputs={"image": torch.eye(2)}, targets={"first": torch.tensor([0, 1])}, size=2)
    with patch.object(module, "log"):
        module.validation_step(batch, 0)
        with pytest.raises(ConfigError, match="val/first/loss_ce"):
            module.on_validation_epoch_end()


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

    with pytest.raises(ConfigError, match=r"tasks\.first\.metrics.*eval"):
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


def test_metric_names_are_validated_after_applying_collection_prefixes() -> None:
    collection = MetricCollection({"date": _RecordingMetric()}, prefix="up")
    with pytest.raises(ConfigError, match=r"tasks\.first\.metrics.*update"):
        _module({"first": {None: collection}})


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
        ) -> MetricInputs | None:
            self.calls.append(view)
            return MetricInputs(model_output.outputs[self.name], batch.targets[self.name])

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


class _ChartMetric(Metric):
    def __init__(self, value: object) -> None:
        super().__init__(compute_with_cache=False)
        self.value = value
        self.computations = 0

    def update(self, predictions: torch.Tensor, targets: torch.Tensor) -> None:
        pass

    def compute(self) -> object:
        self.computations += 1
        return self.value


def _curve() -> Curve:
    return Curve(
        x=torch.tensor([0.0, 1.0, 2.0]),
        y=torch.tensor([0.25, float("nan"), 1.0]),
        xaxis="Tolerance (years)",
        yaxis="Fraction within tolerance",
    )


def _matrix() -> Matrix:
    return Matrix(
        values=torch.tensor([[1, 7, 0], [3, 0, 9]]),
        xaxis="True class",
        yaxis="Outcome",
        xlabels=("cat", "dog", "fox"),
        ylabels=("incorrect", "correct"),
    )


def test_project_results_reach_two_destinations_once(tmp_path: Path) -> None:
    metrics = {
        "within": _ChartMetric(_curve()),
        "outcomes": _ChartMetric(_matrix()),
        "lines": _ChartMetric({"baseline": _curve(), "candidate": _curve()}),
        "matrices": _ChartMetric({"left": _matrix(), "right": _matrix()}),
    }
    module = _module({"first": {None: metrics}})
    first, second = RecordingTracker(), RecordingTracker()
    loggers = [TrackerLogger(str(i), tracker, module, tmp_path) for i, tracker in enumerate([first, second])]
    with patch.object(TrainingModule, "loggers", new_callable=PropertyMock, return_value=loggers):
        for count in (1, 2):
            _validate_predictions(module, torch.ones(2, 1), torch.zeros(2))
            module.on_validation_epoch_end()
            for member in module.metrics[Stage.VAL]["first"][None].values():
                assert member.computations == count
                assert member.update_count == 0
    assert len(first.curves) == len(second.curves) == 6
    assert len(first.matrices) == len(second.matrices) == 6
    for tracker in (first, second):
        curves = {(title, series): chart for title, series, chart, _ in tracker.curves}
        assert curves.keys() == {
            ("val/first/within", "value"),
            ("val/first/lines", "baseline"),
            ("val/first/lines", "candidate"),
        }
        curve = curves["val/first/within", "value"]
        assert curve.xaxis == "Tolerance (years)"
        assert curve.x.tolist() == [0, 2]
        assert curve.y.tolist() == [0.25, 1.0]
        matrices = {title: chart for title, chart, _ in tracker.matrices}
        assert matrices.keys() == {"val/first/outcomes", "val/first/matrices/left", "val/first/matrices/right"}
        matrix = matrices["val/first/outcomes"]
        assert matrix.values.tolist() == [[1, 7, 0], [3, 0, 9]]
        assert matrix.xlabels == ("cat", "dog", "fox")
        assert matrix.ylabels == ("incorrect", "correct")
    assert first.curves[0][2] is second.curves[0][2]
    assert first.matrices[0][1] is second.matrices[0][1]


@pytest.mark.parametrize(
    "bad",
    [
        replace(_curve(), x=torch.ones(5)),
        replace(_curve(), yaxis=" "),
        replace(_matrix(), xlabels=("one", "two")),
        replace(_matrix(), ylabels=("one", "two", "three")),
        {"a": _curve(), "b": _matrix()},
        {"a": _matrix(), "b": 1.0},
        {"a": {"b": _curve()}},
        {" ": _curve()},
    ],
)
def test_bad_chart_prevents_any_publication_and_resets(tmp_path: Path, bad: object) -> None:
    module = _module(
        {"first": {None: {"a": _RecordingMetric(), "other": _ChartMetric(_curve()), "z": _ChartMetric(bad)}}}
    )
    tracker = RecordingTracker()
    loggers = [TrackerLogger("team", tracker, module, tmp_path)]
    _validate_predictions(module, torch.ones(2, 1), torch.zeros(2))
    with (
        patch.object(TrainingModule, "loggers", new_callable=PropertyMock, return_value=loggers),
        patch.object(module, "log") as log,
        pytest.raises(ConfigError, match="val/first/z"),
    ):
        module.on_validation_epoch_end()
    log.assert_not_called()
    assert tracker.curves == []
    assert module.metrics[Stage.VAL]["first"][None]["z"].update_count == 0


def test_project_chart_requires_tracker_and_cannot_overwrite_loss() -> None:
    module = _module({"first": {None: {"within": _ChartMetric(_curve())}}})
    _validate_predictions(module, torch.ones(2, 1), torch.zeros(2))
    with pytest.raises(ConfigError, match=r"val/first/within.*tracking"):
        module.on_validation_epoch_end()
    cast(_ConstantTask, module.tasks["first"]).extra_logs = {"within": 1.0}
    _validate_predictions(module, torch.ones(2, 1), torch.zeros(2))
    with pytest.raises(ConfigError, match=r"Duplicate.*val/first/within"):
        module.on_validation_epoch_end()


def test_undefined_series_is_skipped_once_for_all_destinations(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    result = {"good": _curve(), "absent": replace(_curve(), y=torch.full((3,), torch.nan))}
    module = _module({"first": {None: {"within": _ChartMetric(result)}}})
    trackers = [RecordingTracker(), RecordingTracker()]
    loggers = [TrackerLogger(str(i), tracker, module, tmp_path) for i, tracker in enumerate(trackers)]
    with patch.object(TrainingModule, "loggers", new_callable=PropertyMock, return_value=loggers):
        _validate_predictions(module, torch.ones(2, 1), torch.zeros(2))
        module.on_validation_epoch_end()
        with patch.object(TrainingModule, "global_rank", new_callable=PropertyMock, return_value=1):
            _validate_predictions(module, torch.ones(2, 1), torch.zeros(2))
            module.on_validation_epoch_end()
    assert caplog.text.count("absent") == 1
    assert "val/first/within" in caplog.text
    for tracker in trackers:
        assert [series for _, series, _, _ in tracker.curves] == ["good"]
    assert module.metrics[Stage.VAL]["first"][None]["within"].computations == 2


def test_persistent_metric_keys_survive_strict_reload() -> None:
    count = _RecordingMetric()
    count.persistent(True)
    metrics: dict[str, TaskMetricGroups] = {"first": {None: {"count": count}}}
    module = _module(metrics)
    _validate_predictions(module, torch.ones(2, 1), torch.zeros(2))
    state = module.state_dict()
    assert {key for key in state if key.endswith(".updates")} == {
        f"_metric_modules.{index}.count.updates" for index in range(3)
    }
    restored = _module(metrics)
    restored.load_state_dict(state, strict=True)
    counts = [cast(_RecordingMetric, restored.metrics[stage]["first"][None]["count"]) for stage in Stage]
    assert [metric.updates.item() for metric in counts] == [0, 1, 0]


def test_python_task_key_names_both_the_loss_and_metrics() -> None:
    module = TrainingModule(
        model=_TinyModel(),
        tasks={"score": _ConstantTask("first", 1.0, 2.0)},
        metrics={"score": {None: {"count": _RecordingMetric()}}},
        optimizer_factory=lambda params: torch.optim.SGD(params, lr=0.1),
    )
    with patch.object(module, "log") as log:
        module.validation_step(_batch(), 0)
        module.on_validation_epoch_end()
    assert {call.args[0]: call.args[1].item() for call in log.call_args_list} == {
        "val/score/loss": 2.0,
        "val/loss": 2.0,
        "val/score/count": 1.0,
    }


@pytest.mark.parametrize("mixed", [{"value": 1.0, "line": _curve()}, {"line": _curve(), "value": 1.0}])
def test_mixed_metric_error_does_not_depend_on_first_entry(mixed: dict[str, object]) -> None:
    module = _module({"first": {None: {"mixed": _ChartMetric(mixed)}}})
    _validate_predictions(module, torch.ones(2, 1), torch.zeros(2))
    with pytest.raises(ConfigError, match=r"val/first/mixed.*only scalars, only curves or only matrices"):
        module.on_validation_epoch_end()


def test_native_pr_preserves_last_point_after_undefined_precision(tmp_path: Path) -> None:
    module = _module({"first": {None: {"pr": MulticlassPrecisionRecallCurve(3, thresholds=4)}}})
    tracker = RecordingTracker()
    logger = TrackerLogger("team", tracker, module, tmp_path)
    scores = torch.tensor([[0.5, 0.4, 0.1], [0.1, 0.8, 0.1], [0.2, 0.2, 0.6]])
    _validate_predictions(module, scores, torch.arange(3))
    with patch.object(TrainingModule, "loggers", new_callable=PropertyMock, return_value=[logger]):
        module.on_validation_epoch_end()
    [(line, step)] = [(c, s) for title, name, c, s in tracker.curves if title == "val/first/pr" and name == "0"]
    assert step == 0
    torch.testing.assert_close(line.x, torch.tensor([1.0, 1.0, 0.0]))
    torch.testing.assert_close(line.y, torch.tensor([1 / 3, 1.0, 1.0]))


def test_training_module_without_optimizer_factory_supports_test_only() -> None:
    module = TrainingModule(
        model=_TinyModel(),
        tasks={"first": _ConstantTask("first", 1.0, 2.0)},
        metrics={"first": {None: {"count": _RecordingMetric()}}},
        optimizer_factory=None,
    )
    with patch.object(module, "log") as log:
        module.test_step(_batch(), 0)
        module.on_test_epoch_end()
    assert {call.args[0]: call.args[1].item() for call in log.call_args_list} == {
        "test/first/loss": 2.0,
        "test/loss": 2.0,
        "test/first/count": 1.0,
    }
    with pytest.raises(ConfigError, match="requires an optimizer_factory for training"):
        module.configure_optimizers()


def test_training_module_train_metrics_false_skips_train_only() -> None:
    task = _ConstantTask("first", 1.0, 2.0, extra_logs={"loss_ce": 0.5})
    module = TrainingModule(
        model=_TinyModel(),
        tasks={"first": task},
        metrics={"first": {None: {"count": _RecordingMetric()}}},
        optimizer_factory=None,
        train_metrics=False,
    )
    assert module.metric_directions() == {"first/count": None}

    with patch.object(task, "metric_inputs", wraps=task.metric_inputs) as spy, patch.object(module, "log") as log:
        module.training_step(_batch(), 0)
        module.on_train_epoch_end()
        assert spy.call_count == 0
        train_logs = {call.args[0]: float(call.args[1]) for call in log.call_args_list}
        assert train_logs == {"train/first/loss": 2.0, "train/first/loss_ce": 0.5, "train/loss": 2.0}

    with patch.object(module, "log") as log:
        module.validation_step(_batch(), 0)
        module.on_validation_epoch_end()
        val_logs = {call.args[0]: float(call.args[1]) for call in log.call_args_list}
        assert val_logs == {
            "val/first/loss": 2.0,
            "val/first/loss_ce": 0.5,
            "val/loss": 2.0,
            "val/first/count": 1.0,
        }

    with patch.object(module, "log") as log:
        module.test_step(_batch(), 0)
        module.on_test_epoch_end()
        test_logs = {call.args[0]: float(call.args[1]) for call in log.call_args_list}
        assert test_logs == {
            "test/first/loss": 2.0,
            "test/first/loss_ce": 0.5,
            "test/loss": 2.0,
            "test/first/count": 1.0,
        }
