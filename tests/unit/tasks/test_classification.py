"""Tests for ClassificationTask."""

import pytest
import torch
from torch import nn
from torchmetrics.classification import BinaryAccuracy, MultilabelAccuracy

from mlfw.core import (
    CATALOG,
    Batch,
    ConfigError,
    Geometry,
    Layout,
    ModelError,
    ModelOutput,
    Stage,
    TargetInfo,
    TensorInfo,
)
from mlfw.losses import CompositeLoss, FocalLoss
from mlfw.tasks import BinaryClassificationTask, ClassificationTask, MultilabelTask


def test_classification_task_derives_head_width_and_uses_cross_entropy_with_ignore_index() -> None:
    info = TargetInfo(name="breed", classes=("a", "b", "c"), ignore_index=-100)
    task = ClassificationTask(info)
    outputs = {"breed": torch.tensor([[2.0, 0.0, -1.0], [0.0, 3.0, 1.0], [5.0, 0.0, 0.0]], requires_grad=True)}
    targets = torch.tensor([0, 1, -100])

    result = task.compute(
        ModelOutput(outputs=outputs), Batch(inputs={}, size=3, targets={"breed": targets}), Stage.TRAIN
    )

    assert task.prediction_info == TensorInfo(layout=Layout.GLOBAL, channels=3)
    assert task.metric_context() == {"num_classes": 3, "ignore_index": -100}
    assert task.loss_context() == {"ignore_index": -100, "num_classes": 3, "mode": "multiclass"}
    assert torch.allclose(result.loss, nn.CrossEntropyLoss(ignore_index=-100)(outputs["breed"], targets))
    assert result.loss.requires_grad
    assert CATALOG.registry("tasks").get("classification") is ClassificationTask


def test_classification_task_handles_all_ignored_batch_without_nan() -> None:
    info = TargetInfo(name="breed", classes=("a", "b"), ignore_index=255)
    task = ClassificationTask(info)
    logits = torch.tensor([[1.0, -1.0], [0.5, 0.2]], requires_grad=True)
    result = task.compute(
        ModelOutput(outputs={"breed": logits}),
        Batch(inputs={}, size=2, targets={"breed": torch.tensor([255, 255])}),
        Stage.TRAIN,
    )
    assert torch.isfinite(result.loss)
    assert result.loss.item() == 0.0
    result.loss.backward()


@pytest.mark.parametrize(
    ("target", "match"),
    [
        (TargetInfo(name="breed"), "at least 2 classes"),
        (TargetInfo(name="breed", classes=("only",)), "at least 2 classes"),
        (TargetInfo(name="breed", classes=("a", "b"), geometry=Geometry.MASK), "global"),
        (TargetInfo(name="breed", classes=("a", "b"), open_set=True), "open-set"),
    ],
)
def test_classification_task_rejects_incompatible_target_info(target: TargetInfo, match: str) -> None:
    with pytest.raises(ConfigError, match=match):
        ClassificationTask(target)


@pytest.mark.parametrize("task", [ClassificationTask, BinaryClassificationTask])
def test_single_label_tasks_reject_multilabel_targets(
    task: type[ClassificationTask] | type[BinaryClassificationTask],
) -> None:
    with pytest.raises(ConfigError, match=r"tags.*class index"):
        task(TargetInfo(name="tags", classes=("sun", "rain"), num_outputs=2))


@pytest.mark.parametrize("num_outputs", [None, 1])
def test_multilabel_requires_one_output_per_class(num_outputs: int | None) -> None:
    with pytest.raises(ConfigError, match=r"tags.*one output per class"):
        MultilabelTask(TargetInfo(name="tags", classes=("sun", "rain"), num_outputs=num_outputs))


def test_classification_task_metric_inputs_handles_soft_targets_and_predict() -> None:
    info = TargetInfo(name="breed", classes=("a", "b", "c"), ignore_index=-100)
    task = ClassificationTask(info)
    logits = torch.tensor([[1.0, 2.0, 3.0], [3.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    # Row 2 was zeroed by MixUp because it touched ignore_index.
    soft_targets = torch.tensor([[0.1, 0.2, 0.7], [0.8, 0.2, 0.0], [0.0, 0.0, 0.0]])
    pair = task.metric_inputs(
        ModelOutput(outputs={"breed": logits}),
        Batch(inputs={}, size=3, targets={"breed": soft_targets}),
        Stage.TRAIN,
    )
    assert pair is not None
    assert torch.equal(pair[0], logits[:2])
    assert pair[1].tolist() == [2, 0]

    # All-zeroed soft batch skips metric update cleanly.
    all_zero = Batch(inputs={}, size=3, targets={"breed": torch.zeros(3, 3)})
    assert task.metric_inputs(ModelOutput(outputs={"breed": logits}), all_zero, Stage.TRAIN) is None

    probs = task.predict(logits)
    assert torch.allclose(probs, logits.softmax(dim=1))


def test_classification_task_logs_composite_loss_components() -> None:
    info = TargetInfo(name="breed", classes=("a", "b"))
    task = ClassificationTask(info)
    task.set_loss(
        CompositeLoss(
            losses={"ce": nn.CrossEntropyLoss(), "focal": FocalLoss(gamma=2.0)},
            weights={"ce": 0.5, "focal": 0.5},
        ),
    )
    logits = torch.tensor([[1.5, -0.5], [-0.2, 0.8]], requires_grad=True)
    result = task.compute(
        ModelOutput(outputs={"breed": logits}),
        Batch(inputs={}, size=2, targets={"breed": torch.tensor([0, 1])}),
        Stage.TRAIN,
    )
    assert set(result.metrics) == {"loss_ce", "loss_focal"}
    assert result.loss.requires_grad


def test_classification_task_soft_targets_work_with_custom_ignore_index_and_exclude_zero_rows() -> None:
    info = TargetInfo(name="breed", classes=("a", "b", "c"), ignore_index=255)
    task = ClassificationTask(info)
    logits = torch.tensor([[2.0, 0.0, -1.0], [0.0, 2.0, 0.0], [5.0, -5.0, 0.0]], requires_grad=True)
    # Row 2 was zeroed by MixUp/CutMix because it touched ignore_index=255.
    soft = torch.tensor([[0.8, 0.2, 0.0], [0.1, 0.9, 0.0], [0.0, 0.0, 0.0]])

    result = task.compute(
        ModelOutput(outputs={"breed": logits}), Batch(inputs={}, size=3, targets={"breed": soft}), Stage.TRAIN
    )
    expected = nn.CrossEntropyLoss()(logits[:2], soft[:2])
    assert torch.isclose(result.loss, expected)
    result.loss.backward()
    assert logits.grad is not None
    assert logits.grad[2].tolist() == [0.0, 0.0, 0.0]


def test_binary_classification_reports_the_rejected_bce_term_and_keeps_its_loss() -> None:
    task = BinaryClassificationTask(TargetInfo(name="defect", classes=("ok", "bad")))
    original = task.loss
    nested = CompositeLoss({"aux": CompositeLoss({"raw": nn.BCEWithLogitsLoss()})})

    with pytest.raises(ConfigError, match=r"defect.*loss\.aux\.raw.*_target_: bce"):
        task.set_loss(nested)
    assert task.loss is original


def test_binary_classification_task_contracts_mixup_and_torchmetrics() -> None:
    info = TargetInfo(name="defect", classes=("ok", "defect"), ignore_index=255)
    task = BinaryClassificationTask(info)

    assert CATALOG.registry("tasks").get("binary_classification") is BinaryClassificationTask
    assert task.prediction_info == TensorInfo(layout=Layout.GLOBAL, channels=1)
    assert task.loss_context() == {"ignore_index": 255, "num_classes": 2, "mode": "binary"}
    assert task.metric_context() == {"ignore_index": 255}

    logits = torch.tensor([[2.0], [-2.0], [5.0]], requires_grad=True)
    targets = torch.tensor([1, 0, 255])
    result = task.compute(
        ModelOutput(outputs={"defect": logits}), Batch(inputs={}, size=3, targets={"defect": targets}), Stage.TRAIN
    )
    expected = nn.BCEWithLogitsLoss()(logits[:2], torch.tensor([[1.0], [0.0]]))
    assert torch.isclose(result.loss, expected)

    # Real BinaryAccuracy metric receives metric_context + metric_inputs cleanly.
    metric = BinaryAccuracy(**task.metric_context())
    pair = task.metric_inputs(
        ModelOutput(outputs={"defect": logits}), Batch(inputs={}, size=3, targets={"defect": targets}), Stage.VAL
    )
    assert pair is not None
    metric.update(*pair)
    assert metric.compute().item() == 1.0

    # MixUp 2-column soft targets with zeroed ignore row.
    soft = torch.tensor([[0.1, 0.9], [0.8, 0.2], [0.0, 0.0]])
    soft_pair = task.metric_inputs(
        ModelOutput(outputs={"defect": logits}), Batch(inputs={}, size=3, targets={"defect": soft}), Stage.TRAIN
    )
    assert soft_pair is not None
    assert soft_pair[0].shape == (2,)
    assert soft_pair[1].tolist() == [1, 0]
    assert torch.allclose(task.predict(logits), logits.sigmoid())

    # Logits inside [0, 1] (0.2, 0.3 -> sigmoid > 0.5) must still classify as positive 1, not as probs < 0.5.
    small_logits = torch.tensor([[0.2], [0.3]])
    small_pair = task.metric_inputs(
        ModelOutput(outputs={"defect": small_logits}),
        Batch(inputs={}, size=2, targets={"defect": torch.tensor([1, 1])}),
        Stage.VAL,
    )
    assert small_pair is not None
    acc_small = BinaryAccuracy(**task.metric_context())
    acc_small.update(*small_pair)
    assert acc_small.compute().item() == 1.0

    # Raw torch.nn.BCEWithLogitsLoss is rejected directly and inside CompositeLoss.
    with pytest.raises(ConfigError, match="_target_: bce"):
        BinaryClassificationTask(info, loss=nn.BCEWithLogitsLoss())
    with pytest.raises(ConfigError, match="_target_: bce"):
        task.set_loss(CompositeLoss({"bce": nn.BCEWithLogitsLoss()}))

    with pytest.raises(ConfigError, match="exactly 2 classes"):
        BinaryClassificationTask(TargetInfo(name="defect", classes=("a", "b", "c")))
    with pytest.raises(ModelError, match=r"\(B, 1\)"):
        task.compute(
            ModelOutput(outputs={"defect": torch.zeros(2, 2)}),
            Batch(inputs={}, size=2, targets={"defect": torch.tensor([0, 1])}),
            Stage.TRAIN,
        )


def test_multilabel_task_contracts_soft_targets_and_torchmetrics() -> None:
    info = TargetInfo(name="tags", classes=("sun", "rain", "fog"), num_outputs=3)
    task = MultilabelTask(info)

    assert CATALOG.registry("tasks").get("multilabel") is MultilabelTask
    assert task.prediction_info == TensorInfo(layout=Layout.GLOBAL, channels=3)
    assert task.loss_context() == {"num_classes": 3, "mode": "multilabel"}
    assert task.metric_context() == {"num_labels": 3}

    logits = torch.tensor([[2.0, -2.0, 2.0], [-2.0, 2.0, -2.0]], requires_grad=True)
    targets = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    result = task.compute(
        ModelOutput(outputs={"tags": logits}), Batch(inputs={}, size=2, targets={"tags": targets}), Stage.TRAIN
    )
    assert torch.isclose(result.loss, nn.BCEWithLogitsLoss()(logits, targets))

    # MixUp soft targets are thresholded at 0.5 for MultilabelAccuracy.
    soft = torch.tensor([[0.8, 0.2, 0.6], [0.1, 0.9, 0.3]])
    metric = MultilabelAccuracy(**task.metric_context())
    pair = task.metric_inputs(
        ModelOutput(outputs={"tags": logits}), Batch(inputs={}, size=2, targets={"tags": soft}), Stage.TRAIN
    )
    assert pair is not None
    metric.update(*pair)
    assert metric.compute().item() == 1.0
    assert torch.allclose(task.predict(logits), logits.sigmoid())

    # Logits inside [0, 1] (0.2, 0.3 -> sigmoid > 0.5) must yield accuracy 1.0 on all-positive targets.
    small_ml_pair = task.metric_inputs(
        ModelOutput(outputs={"tags": torch.tensor([[0.2, 0.3, 0.4]])}),
        Batch(inputs={}, size=1, targets={"tags": torch.tensor([[1.0, 1.0, 1.0]])}),
        Stage.VAL,
    )
    assert small_ml_pair is not None
    small_ml_metric = MultilabelAccuracy(**task.metric_context())
    small_ml_metric.update(*small_ml_pair)
    assert small_ml_metric.compute().item() == 1.0

    with pytest.raises(ConfigError, match="at least 1 label"):
        MultilabelTask(TargetInfo(name="tags", num_outputs=3))
    with pytest.raises(ModelError, match=r"\(B, 3\)"):
        task.compute(
            ModelOutput(outputs={"tags": torch.zeros(2, 2)}),
            Batch(inputs={}, size=2, targets={"tags": targets}),
            Stage.TRAIN,
        )
