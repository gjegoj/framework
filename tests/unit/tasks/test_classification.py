"""Tests for ClassificationTask."""

import math
from typing import Literal

import pytest
import torch
from torch import nn
from torchmetrics.classification import BinaryAccuracy, BinaryAUROC, MulticlassAUROC, MultilabelAccuracy

from mlfw.core import (
    CATALOG,
    Batch,
    ConfigError,
    DataError,
    Geometry,
    Layout,
    ModelError,
    ModelOutput,
    Stage,
    TargetInfo,
    TensorInfo,
)
from mlfw.losses import CompositeLoss, FocalLoss
from mlfw.tasks import (
    BinaryClassificationTask,
    BinarySegmentationTask,
    BinnedRegressionTask,
    ClassificationTask,
    MultilabelTask,
    SegmentationTask,
    Task,
)


@pytest.mark.parametrize(
    ("task", "view"),
    [
        (ClassificationTask(TargetInfo("label", classes=("a", "b"))), None),
        (SegmentationTask(TargetInfo("label", classes=("a", "b"), geometry=Geometry.MASK)), None),
        (BinnedRegressionTask(TargetInfo("label", num_outputs=1, value_range=(0, 1)), num_bins=2), "bins"),
    ],
)
def test_multiclass_metrics_receive_probabilities_independent_of_batch_size(task: Task, view: str | None) -> None:
    # Only the first two rows would be mistaken for probabilities by TorchMetrics.
    logits = torch.tensor([[0.8, 0.7], [0.1, 0.5], [2, 1.5], [1.5, 2]], dtype=torch.float16)
    labels = torch.tensor([0, 1, 0, 1])
    if isinstance(task, SegmentationTask):
        logits, labels = logits[:, :, None, None], labels[:, None, None]
    for batch_size in (4, 2):
        auc = MulticlassAUROC(num_classes=2)
        for output, target in zip(logits.split(batch_size), labels.split(batch_size), strict=True):
            batch = Batch(inputs={}, size=batch_size, targets={"label": target.float() if view == "bins" else target})
            pair = task.metric_inputs(ModelOutput({"label": output}), batch, Stage.VAL, view=view)
            assert pair is not None
            torch.testing.assert_close(pair.preds, output.float().softmax(dim=1))
            torch.testing.assert_close(pair.target, target)
            auc.update(pair.preds, pair.target)
        assert auc.compute().item() == 1.0


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "task",
    [
        BinaryClassificationTask(TargetInfo("label", classes=("a", "b"))),
        MultilabelTask(TargetInfo("label", classes=("a", "b"), num_outputs=2)),
        BinarySegmentationTask(TargetInfo("label", classes=("a", "b"), geometry=Geometry.MASK)),
    ],
)
def test_sigmoid_preserves_the_order_of_confident_predictions(task: Task, dtype: torch.dtype) -> None:
    logits = torch.tensor([9.0, 8.5, 10.0, 8.75], dtype=dtype)
    if isinstance(task, BinarySegmentationTask):
        logits = logits.reshape(1, 1, 2, 2)
    else:
        logits = logits.reshape(-1, task.output_info.channels)
    with torch.autocast("cpu", dtype=dtype):
        probabilities = task.predict(logits)
    assert BinaryAUROC()(probabilities.flatten(), torch.tensor([1, 0, 1, 0])).item() == 1.0
    torch.testing.assert_close(probabilities, logits.float().sigmoid())


def test_classification_task_derives_head_width_and_uses_cross_entropy_with_ignore_index() -> None:
    info = TargetInfo(name="breed", classes=("a", "b", "c"), ignore_index=-100)
    task = ClassificationTask(info)
    task.set_loss()
    outputs = {"breed": torch.tensor([[2.0, 0.0, -1.0], [0.0, 3.0, 1.0], [5.0, 0.0, 0.0]], requires_grad=True)}
    targets = torch.tensor([0, 1, -100])

    result = task.compute_loss(
        ModelOutput(outputs=outputs), Batch(inputs={}, size=3, targets={"breed": targets}), Stage.TRAIN
    )

    assert task.output_info == TensorInfo(layout=Layout.GLOBAL, channels=3)
    assert task.metric_kwargs() == {"num_classes": 3, "ignore_index": -100}
    assert task.loss_kwargs() == {
        "ignore_index": -100,
        "num_classes": 3,
        "mode": "multiclass",
        "leaf_classes": ["a", "b", "c"],
    }
    assert torch.allclose(result.loss, nn.CrossEntropyLoss(ignore_index=-100)(outputs["breed"], targets))
    assert result.loss.requires_grad
    assert CATALOG.registry("tasks").get("classification") is ClassificationTask


def test_classification_requires_the_declared_channel_count() -> None:
    task = ClassificationTask(TargetInfo("species", classes=("cat", "dog")))
    task.set_loss()
    batch = Batch(inputs={}, size=2, targets={"species": torch.tensor([0, 1])})
    with pytest.raises(ModelError, match=r"species.*\(B, 2\).*\(2, 3\)"):
        task.compute_loss(ModelOutput(outputs={"species": torch.zeros(2, 3)}), batch, Stage.TRAIN)


@pytest.mark.parametrize("output", [torch.zeros(2, 2), torch.ones(3, 2, dtype=torch.long)])
def test_classification_checks_batch_size_and_floating_output(output: torch.Tensor) -> None:
    task = ClassificationTask(TargetInfo("species", classes=("cat", "dog")))
    task.set_loss()
    batch = Batch({}, size=3, targets={"species": torch.zeros(len(output), dtype=torch.long)})
    for evaluate in (task.compute_loss, task.metric_inputs):
        with pytest.raises(ModelError, match=r"species.*(batch size 3|floating-point)"):
            evaluate(ModelOutput({"species": output}), batch, Stage.VAL)


@pytest.mark.parametrize("labels", [torch.tensor([0]), torch.tensor(1), torch.tensor([0.0, 1.0]), torch.ones(2, 3)])
def test_classification_rejects_malformed_indices_and_soft_labels(labels: torch.Tensor) -> None:
    task = ClassificationTask(TargetInfo("species", classes=("cat", "dog")))
    task.set_loss()
    batch = Batch({}, size=2, targets={"species": labels})
    for evaluate in (task.compute_loss, task.metric_inputs):
        with pytest.raises(DataError, match=r"species.*target"):
            evaluate(ModelOutput({"species": torch.zeros(2, 2)}), batch, Stage.VAL)


def test_missing_supervision_fails_for_loss_but_skips_metric_updates() -> None:
    task = ClassificationTask(TargetInfo("species", classes=("cat", "dog")))
    task.set_loss()
    batch = Batch(inputs={}, size=1)
    output = ModelOutput(outputs={"species": torch.zeros(1, 2)})
    missing = ModelOutput(outputs={})
    with pytest.raises(ModelError, match=r"species.*missing model output"):
        task.compute_loss(missing, batch, Stage.TRAIN)
    with pytest.raises(DataError, match=r"species.*missing target"):
        task.compute_loss(output, batch, Stage.TRAIN)
    assert task.metric_inputs(output, batch, Stage.VAL) is None
    assert task.metric_inputs(missing, batch, Stage.VAL) is None


def test_classification_task_handles_all_ignored_batch_without_nan() -> None:
    info = TargetInfo(name="breed", classes=("a", "b"), ignore_index=255)
    task = ClassificationTask(info)
    task.set_loss()
    logits = torch.tensor([[1.0, -1.0], [0.5, 0.2]], requires_grad=True)
    result = task.compute_loss(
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


def test_inherited_task_errors_identify_the_project_class_and_configured_name() -> None:
    class BreedTask(ClassificationTask):
        pass

    with pytest.raises(ConfigError, match=r"BreedTask 'breed'.*at least 2 classes"):
        BreedTask(TargetInfo("breed"))
    with pytest.raises(ConfigError, match=r"BreedTask 'breed'.*weight"):
        BreedTask(TargetInfo("breed", classes=("a", "b")), weight=-1)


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
    torch.testing.assert_close(pair.preds, logits[:2].softmax(dim=1), rtol=0, atol=0)
    assert pair.target.tolist() == [2, 0]
    assert pair.row_indices is not None and pair.row_indices.tolist() == [0, 1]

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
    result = task.compute_loss(
        ModelOutput(outputs={"breed": logits}),
        Batch(inputs={}, size=2, targets={"breed": torch.tensor([0, 1])}),
        Stage.TRAIN,
    )
    assert set(result.logs) == {"loss_ce", "loss_focal"}
    assert result.loss.requires_grad


def test_classification_task_soft_targets_work_with_custom_ignore_index_and_exclude_zero_rows() -> None:
    info = TargetInfo(name="breed", classes=("a", "b", "c"), ignore_index=255)
    task = ClassificationTask(info)
    task.set_loss()
    logits = torch.tensor([[2.0, 0.0, -1.0], [0.0, 2.0, 0.0], [5.0, -5.0, 0.0]], requires_grad=True)
    # Row 2 was zeroed by MixUp/CutMix because it touched ignore_index=255.
    soft = torch.tensor([[0.8, 0.2, 0.0], [0.1, 0.9, 0.0], [0.0, 0.0, 0.0]])

    result = task.compute_loss(
        ModelOutput(outputs={"breed": logits}), Batch(inputs={}, size=3, targets={"breed": soft}), Stage.TRAIN
    )
    expected = nn.CrossEntropyLoss()(logits[:2], soft[:2])
    assert torch.isclose(result.loss, expected)
    result.loss.backward()
    assert logits.grad is not None
    assert logits.grad[2].tolist() == [0.0, 0.0, 0.0]


def test_binary_classification_reports_the_rejected_bce_term_and_keeps_its_loss() -> None:
    task = BinaryClassificationTask(TargetInfo(name="defect", classes=("ok", "bad")))
    task.set_loss()
    original = task.loss
    nested = CompositeLoss({"aux": CompositeLoss({"raw": nn.BCEWithLogitsLoss()})})

    with pytest.raises(ConfigError, match=r"defect.*loss\.losses\.aux\.losses\.raw.*_target_: bce"):
        task.set_loss(nested)
    assert task.loss is original


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("mode", ["binary", "multilabel"])
@pytest.mark.parametrize("focal", [False, True])
def test_soft_targets_preserve_small_gradients_under_autocast(
    dtype: torch.dtype, mode: Literal["binary", "multilabel"], focal: bool
) -> None:
    # Both probabilities round to 0.5 in FP16 and BF16, which would erase the gradient at zero logits.
    delta = 2**-13
    target = torch.tensor([[0.5 + delta, 0.5 - delta]])
    task: BinaryClassificationTask | MultilabelTask
    if mode == "binary":
        task = BinaryClassificationTask(TargetInfo("label", classes=("a", "b")))
        expected = torch.tensor([[delta]])
    else:
        task = MultilabelTask(TargetInfo("label", classes=("a", "b"), num_outputs=2))
        expected = torch.tensor([[-delta / 2, delta / 2]])
    if focal:
        task.set_loss(FocalLoss(mode=mode, gamma=2))
        # At zero logits the derivative for gamma=2 is this multiple of the BCE derivative.
        expected *= 0.25 + 0.5 * math.log(2)
    else:
        task.set_loss()

    logits = torch.zeros_like(expected, dtype=dtype, requires_grad=True)
    batch = Batch(inputs={}, size=1, targets={"label": target})
    with torch.autocast("cpu", dtype=dtype):
        result = task.compute_loss(ModelOutput(outputs={"label": logits}), batch, Stage.TRAIN)
    result.loss.backward()

    torch.testing.assert_close(logits.grad, expected.to(dtype), rtol=0, atol=0)


@pytest.mark.parametrize("shape", [(3,), (3, 1)])
def test_binary_metrics_threshold_probabilities_without_truncation(shape: tuple[int, ...]) -> None:
    task = BinaryClassificationTask(TargetInfo("defect", classes=("ok", "bad")))
    batch = Batch({}, size=3, targets={"defect": torch.tensor([0.8, 0.2, 0.5]).reshape(shape)})
    pair = task.metric_inputs(ModelOutput({"defect": torch.zeros(3, 1)}), batch, Stage.VAL)
    assert pair is not None
    torch.testing.assert_close(pair.target, torch.tensor([1, 0, 1]))


def test_binary_classification_rejects_two_columns_of_hard_labels() -> None:
    task = BinaryClassificationTask(TargetInfo("defect", classes=("ok", "bad")))
    task.set_loss()
    batch = Batch({}, size=2, targets={"defect": torch.eye(2, dtype=torch.long)})
    for evaluate in (task.compute_loss, task.metric_inputs):
        with pytest.raises(DataError, match=r"defect.*target"):
            evaluate(ModelOutput({"defect": torch.zeros(2, 1)}), batch, Stage.VAL)


def test_binary_classification_task_contracts_mixup_and_torchmetrics() -> None:
    info = TargetInfo(name="defect", classes=("ok", "defect"), ignore_index=255)
    task = BinaryClassificationTask(info)
    task.set_loss()

    assert CATALOG.registry("tasks").get("binary_classification") is BinaryClassificationTask
    assert task.output_info == TensorInfo(layout=Layout.GLOBAL, channels=1)
    assert task.loss_kwargs() == {"ignore_index": 255, "num_classes": 2, "mode": "binary"}
    assert task.metric_kwargs() == {"ignore_index": 255}

    logits = torch.tensor([[2.0], [-2.0], [5.0]], requires_grad=True)
    targets = torch.tensor([1, 0, 255])
    batch = Batch(inputs={}, size=3, targets={"defect": targets}).to("cpu")
    result = task.compute_loss(ModelOutput(outputs={"defect": logits}), batch, Stage.TRAIN)
    expected = nn.BCEWithLogitsLoss()(logits[:2], torch.tensor([[1.0], [0.0]]))
    assert torch.isclose(result.loss, expected)
    result.loss.backward()
    assert logits.grad is not None
    assert logits.grad[2].item() == 0.0

    # Real BinaryAccuracy metric receives metric_kwargs + metric_inputs cleanly.
    metric = BinaryAccuracy(**task.metric_kwargs())
    pair = task.metric_inputs(
        ModelOutput(outputs={"defect": logits}), Batch(inputs={}, size=3, targets={"defect": targets}), Stage.VAL
    )
    assert pair is not None
    metric.update(pair.preds, pair.target)
    assert metric.compute().item() == 1.0

    # MixUp 2-column soft targets with zeroed ignore row.
    soft = torch.tensor([[0.1, 0.9], [0.8, 0.2], [0.0, 0.0]])
    soft_pair = task.metric_inputs(
        ModelOutput(outputs={"defect": logits}), Batch(inputs={}, size=3, targets={"defect": soft}), Stage.TRAIN
    )
    assert soft_pair is not None
    assert soft_pair.preds.shape == (2,)
    assert soft_pair.target.tolist() == [1, 0]
    assert soft_pair.row_indices is not None and soft_pair.row_indices.tolist() == [0, 1]
    assert torch.allclose(task.predict(logits), logits.sigmoid())

    # Logits inside [0, 1] (0.2, 0.3 -> sigmoid > 0.5) must still classify as positive 1, not as probs < 0.5.
    small_logits = torch.tensor([[0.2], [0.3]])
    small_pair = task.metric_inputs(
        ModelOutput(outputs={"defect": small_logits}),
        Batch(inputs={}, size=2, targets={"defect": torch.tensor([1, 1])}),
        Stage.VAL,
    )
    assert small_pair is not None
    acc_small = BinaryAccuracy(**task.metric_kwargs())
    acc_small.update(small_pair.preds, small_pair.target)
    assert acc_small.compute().item() == 1.0

    # Raw torch.nn.BCEWithLogitsLoss is rejected directly and inside CompositeLoss.
    with pytest.raises(ConfigError, match="_target_: bce"):
        BinaryClassificationTask(info).set_loss(nn.BCEWithLogitsLoss())
    with pytest.raises(ConfigError, match="_target_: bce"):
        task.set_loss(CompositeLoss({"bce": nn.BCEWithLogitsLoss()}))

    with pytest.raises(ConfigError, match="exactly 2 classes"):
        BinaryClassificationTask(TargetInfo(name="defect", classes=("a", "b", "c")))
    with pytest.raises(ModelError, match=r"\(B, 1\)"):
        task.compute_loss(
            ModelOutput(outputs={"defect": torch.zeros(2, 2)}),
            Batch(inputs={}, size=2, targets={"defect": torch.tensor([0, 1])}),
            Stage.TRAIN,
        )


def test_multilabel_rejects_ignore_index_that_bce_would_train_on() -> None:
    with pytest.raises(ConfigError, match=r"tags.*ignore_index"):
        MultilabelTask(TargetInfo("tags", classes=("sun", "rain"), num_outputs=2, ignore_index=-100))


def test_multilabel_reports_wrong_target_width_as_a_data_error() -> None:
    task = MultilabelTask(TargetInfo("tags", classes=("sun", "rain", "fog"), num_outputs=3))
    task.set_loss()
    batch = Batch({}, size=2, targets={"tags": torch.zeros(2, 2)})
    for evaluate in (task.compute_loss, task.metric_inputs):
        with pytest.raises(DataError, match=r"tags.*target.*\(2, 3\).*\(2, 2\)"):
            evaluate(ModelOutput({"tags": torch.zeros(2, 3)}), batch, Stage.VAL)


def test_multilabel_task_contracts_soft_targets_and_torchmetrics() -> None:
    info = TargetInfo(name="tags", classes=("sun", "rain", "fog"), num_outputs=3)
    task = MultilabelTask(info)
    task.set_loss()

    assert CATALOG.registry("tasks").get("multilabel") is MultilabelTask
    assert task.output_info == TensorInfo(layout=Layout.GLOBAL, channels=3)
    assert task.loss_kwargs() == {"num_classes": 3, "mode": "multilabel"}
    assert task.metric_kwargs() == {"num_labels": 3}

    logits = torch.tensor([[2.0, -2.0, 2.0], [-2.0, 2.0, -2.0]], requires_grad=True)
    targets = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    result = task.compute_loss(
        ModelOutput(outputs={"tags": logits}), Batch(inputs={}, size=2, targets={"tags": targets}), Stage.TRAIN
    )
    assert torch.isclose(result.loss, nn.BCEWithLogitsLoss()(logits, targets))

    # MixUp soft targets are thresholded at 0.5 for MultilabelAccuracy.
    soft = torch.tensor([[0.8, 0.2, 0.6], [0.1, 0.9, 0.3]])
    metric = MultilabelAccuracy(**task.metric_kwargs())
    pair = task.metric_inputs(
        ModelOutput(outputs={"tags": logits}), Batch(inputs={}, size=2, targets={"tags": soft}), Stage.TRAIN
    )
    assert pair is not None
    metric.update(pair.preds, pair.target)
    assert metric.compute().item() == 1.0
    assert torch.allclose(task.predict(logits), logits.sigmoid())

    # Logits inside [0, 1] (0.2, 0.3 -> sigmoid > 0.5) must yield accuracy 1.0 on all-positive targets.
    small_ml_pair = task.metric_inputs(
        ModelOutput(outputs={"tags": torch.tensor([[0.2, 0.3, 0.4]])}),
        Batch(inputs={}, size=1, targets={"tags": torch.tensor([[1.0, 1.0, 1.0]])}),
        Stage.VAL,
    )
    assert small_ml_pair is not None
    small_ml_metric = MultilabelAccuracy(**task.metric_kwargs())
    small_ml_metric.update(small_ml_pair.preds, small_ml_pair.target)
    assert small_ml_metric.compute().item() == 1.0

    with pytest.raises(ConfigError, match="at least 1 label"):
        MultilabelTask(TargetInfo(name="tags", num_outputs=3))
    with pytest.raises(ModelError, match=r"\(B, 3\)"):
        task.compute_loss(
            ModelOutput(outputs={"tags": torch.zeros(2, 2)}),
            Batch(inputs={}, size=2, targets={"tags": targets}),
            Stage.TRAIN,
        )


def test_task_logit_mode_and_zero_loss_contract() -> None:
    assert ClassificationTask.logit_mode == "multiclass"
    assert BinaryClassificationTask.logit_mode == "binary"
    assert MultilabelTask.logit_mode == "multilabel"
    assert SegmentationTask.logit_mode == "multiclass"
    assert BinarySegmentationTask.logit_mode == "binary"

    task = ClassificationTask(TargetInfo("cls", classes=("a", "b")))
    output = torch.randn(2, 2, requires_grad=True)
    with pytest.raises(ConfigError, match="set_loss"):
        task.zero_loss(output)
    task.set_loss()
    result = task.zero_loss(output)
    assert result.loss.item() == 0.0
    assert result.loss.requires_grad
    result.loss.backward()
    assert output.grad is not None
    assert torch.equal(output.grad, torch.zeros_like(output))
