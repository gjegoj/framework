"""Unit tests for per-source test evaluation, edge cases, RNG isolation, and DDP guard."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import lightning
import pytest
import torch
from torch import Tensor, nn
from torchmetrics import Metric
from torchmetrics.classification import (
    BinaryAccuracy,
    MulticlassAccuracy,
    MulticlassAUROC,
    MulticlassConfusionMatrix,
    MulticlassJaccardIndex,
    MulticlassLogAUC,
)
from torchmetrics.regression import MeanAbsoluteError
from torchmetrics.wrappers import BootStrapper, ClasswiseWrapper

from mlfw.core import Batch, ConfigError, DataError, Geometry, ModelOutput, Stage, TargetInfo
from mlfw.data import SOURCE_COLUMN
from mlfw.metrics.retrieval import RecallAtK
from mlfw.tasks import (
    BinnedRegressionTask,
    ClassificationTask,
    MetricInputs,
    MetricLearningTask,
    RegressionTask,
    SegmentationTask,
)
from mlfw.training.metrics import TaskMetricGroups, build_stage_metrics
from mlfw.training.module import TrainingModule


class _RaisingMetric(Metric):
    count: Tensor

    def __init__(self) -> None:
        super().__init__()
        self.add_state("count", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, preds: Tensor, target: Tensor) -> None:
        del preds, target
        self.count += 1

    def compute(self) -> Tensor:
        raise ConfigError("broken custom metric")


class _InputRefRegressionTask(RegressionTask):
    def __init__(self, target_info: TargetInfo) -> None:
        super().__init__(target_info)
        self.predict_calls = 0

    def predict(self, output: Tensor) -> Tensor:
        self.predict_calls += 1
        return output.clone()

    def _metric_inputs(
        self, model_output: ModelOutput, batch: Batch, stage: Stage, *, view: str | None
    ) -> MetricInputs | None:
        del stage, view
        return MetricInputs(model_output.outputs["first"], batch.inputs["ref"])


class _InPlacePredictTask(ClassificationTask):
    def __init__(self, target_info: TargetInfo) -> None:
        super().__init__(target_info)
        self.predict_calls = 0

    def predict(self, output: Tensor) -> Tensor:
        self.predict_calls += 1
        output.copy_(output.softmax(dim=1))
        return output


def test_per_source_mixed_batch_routes_scalars_by_actual_output_and_resets() -> None:
    cls_task = ClassificationTask(TargetInfo("cls", classes=("cat", "dog")))
    seg_task = SegmentationTask(TargetInfo("seg", classes=("bg", "pet"), geometry=Geometry.MASK))
    age_task = RegressionTask(TargetInfo("age", num_outputs=2))

    declared: dict[str, TaskMetricGroups] = {
        "cls": {
            None: {
                "acc": MulticlassAccuracy(num_classes=2, average="macro"),
                "log_auc": MulticlassLogAUC(num_classes=2, average="macro"),
                "per_class_acc": MulticlassAccuracy(num_classes=2, average=None),
                "cw": ClasswiseWrapper(MulticlassAccuracy(num_classes=2, average=None), labels=["cat", "dog"]),
                "cm": MulticlassConfusionMatrix(num_classes=2),
            }
        },
        "seg": {
            None: {
                "iou": MulticlassJaccardIndex(num_classes=2, average="macro"),
                "per_class_iou": MulticlassJaccardIndex(num_classes=2, average=None),
            }
        },
        "age": {
            None: {"mae": MeanAbsoluteError(num_outputs=2)},
        },
    }
    stage_metrics = build_stage_metrics({"cls": cls_task, "seg": seg_task, "age": age_task}, declared)
    test_metrics = stage_metrics[Stage.TEST]
    test_metrics.set_sources(("oxford", "clinic"))

    assert stage_metrics[Stage.TRAIN].sources == ()
    assert stage_metrics[Stage.VAL].sources == ()

    out1 = ModelOutput(
        outputs={
            "cls": torch.tensor([[5.0, -5.0], [-5.0, 5.0], [5.0, -5.0], [-5.0, 5.0]]),
            "seg": torch.tensor(
                [
                    [[[5.0, -5.0]], [[-5.0, 5.0]]],
                    [[[5.0, -5.0]], [[-5.0, 5.0]]],
                    [[[5.0, -5.0]], [[-5.0, 5.0]]],
                    [[[5.0, -5.0]], [[-5.0, 5.0]]],
                ]
            ),
            "age": torch.zeros(4, 2),
        }
    )
    batch1 = Batch(
        inputs={},
        size=4,
        targets={
            "cls": torch.tensor([1, 0, 0, 1]),
            "seg": torch.tensor([[[0, 1]], [[1, 0]], [[0, 1]], [[0, 1]]]),
            "age": torch.ones(4, 2),
        },
        meta={SOURCE_COLUMN: ["oxford", "oxford", "clinic", "clinic"]},
    )
    for name, task in (("cls", cls_task), ("seg", seg_task), ("age", age_task)):
        test_metrics.update(name, task, out1, batch1)

    results = test_metrics.compute()

    assert float(results.scalars["test/source/oxford/cls/acc"]) == 0.0
    assert float(results.scalars["test/source/clinic/cls/acc"]) == 1.0
    assert float(results.scalars["test/source/clinic/cls/log_auc"]) == pytest.approx(1.0)
    assert float(results.scalars["test/source/clinic/seg/iou"]) == 1.0
    assert any(title == "test/cls/cm" for title, _ in results.prepared_matrices())

    source_keys = test_metrics.source_metric_keys()
    assert not any("per_class" in key or "/cw/" in key or "/cm" in key or "age/mae" in key for key in source_keys)
    assert results.source_series["test/source/oxford/cls/acc"] == ("cls/acc", "test/oxford")
    assert results.source_series["test/source/clinic/cls/log_auc"] == ("cls/log_auc", "test/clinic")
    assert "test/cls/per_class_acc_0" in test_metrics.class_metric_keys()
    assert "test/source/oxford/cls/acc" not in test_metrics.class_metric_keys()

    # Second pass after reset must reflect only new data.
    test_metrics.reset()
    out2 = ModelOutput(
        outputs={
            "cls": torch.tensor([[5.0, -5.0], [-5.0, 5.0]]),
            "seg": torch.tensor([[[[5.0, -5.0]], [[-5.0, 5.0]]], [[[5.0, -5.0]], [[-5.0, 5.0]]]]),
            "age": torch.zeros(2, 2),
        }
    )
    batch2 = Batch(
        inputs={},
        size=2,
        targets={
            "cls": torch.tensor([0, 1]),
            "seg": torch.tensor([[[0, 1]], [[0, 1]]]),
            "age": torch.zeros(2, 2),
        },
        meta={SOURCE_COLUMN: ["oxford", "clinic"]},
    )
    for name, task in (("cls", cls_task), ("seg", seg_task), ("age", age_task)):
        test_metrics.update(name, task, out2, batch2)

    results2 = test_metrics.compute()
    assert float(results2.scalars["test/source/oxford/cls/acc"]) == 1.0
    assert float(results2.scalars["test/source/clinic/cls/acc"]) == 1.0


def test_per_source_handles_row_filtering_and_expansion() -> None:
    emb_task = MetricLearningTask(
        TargetInfo("emb", classes=("id0", "id1", "id2"), open_set=True, ignore_index=-1),
        embedding_dim=2,
    )
    binned_task = BinnedRegressionTask(
        TargetInfo("pos", num_outputs=2, value_range=(0.0, 2.0)),
        num_bins=3,
    )
    stage_metrics = build_stage_metrics(
        {"emb": emb_task, "pos": binned_task},
        {
            "emb": {None: {"r1": RecallAtK(k=1)}},
            "pos": {"bins": {"bin_acc": MulticlassAccuracy(num_classes=3, average="micro")}},
        },
    )
    test_metrics = stage_metrics[Stage.TEST]
    test_metrics.set_sources(("oxford", "clinic"))

    out = ModelOutput(
        outputs={
            "emb": torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]),
            # Row 0 (oxford): output 0 predicts bin 0 (gt 0 ok), output 1 predicts bin 2 (gt 2 ok).
            # Row 1 (clinic): output 0 predicts bin 1 (gt 1 ok), output 1 predicts bin 1 (gt 2 wrong).
            "pos": torch.tensor(
                [
                    [10.0, -10.0, -10.0, -10.0, -10.0, 10.0],
                    [-10.0, 10.0, -10.0, -10.0, 10.0, -10.0],
                ]
            ),
        }
    )
    batch = Batch(
        inputs={},
        size=2,
        targets={
            "emb": torch.tensor([0, 0, 1, -1]),
            "pos": torch.tensor([[0.0, 2.0], [1.0, 2.0]]),
        },
        meta={SOURCE_COLUMN: ["oxford", "clinic"]},
    )
    # Use matching 4-row batch for emb, 2-row batch for pos separately.
    emb_batch = Batch(
        inputs={},
        size=5,
        targets={"emb": torch.tensor([0, 0, 1, 1, -1])},
        meta={SOURCE_COLUMN: ["oxford", "oxford", "oxford", "clinic", "clinic"]},
    )
    emb_out = ModelOutput(
        outputs={
            "emb": torch.tensor(
                [
                    [1.0, 0.0],
                    [1.0, 0.0],
                    [0.0, 1.0],
                    [0.0, 1.0],
                    [0.0, 1.0],
                ]
            )
        }
    )
    test_metrics.update("emb", emb_task, emb_out, emb_batch)

    pos_batch = Batch(
        inputs={},
        size=2,
        targets={"pos": batch.targets["pos"]},
        meta={SOURCE_COLUMN: ["oxford", "clinic"]},
    )
    pos_out = ModelOutput(outputs={"pos": out.outputs["pos"]})
    test_metrics.update("pos", binned_task, pos_out, pos_batch)

    results = test_metrics.compute()
    # oxford: 2x id=0 (R@1=1.0), 1x id=1 (nearest neighbor is id=0 -> R@1=0.0) => 2/3.
    assert float(results.scalars["test/source/oxford/emb/r1"]) == pytest.approx(2.0 / 3.0)
    assert "test/source/clinic/emb/r1" not in results.scalars
    assert float(results.scalars["test/source/oxford/pos/bin_acc"]) == pytest.approx(1.0)
    assert float(results.scalars["test/source/clinic/pos/bin_acc"]) == pytest.approx(0.5)


def test_all_ignored_source_slice_skips_until_labeled_batch_arrives(caplog: pytest.LogCaptureFixture) -> None:
    cls_task = ClassificationTask(TargetInfo("cls", classes=("a", "b"), ignore_index=-1))
    seg_task = SegmentationTask(TargetInfo("seg", classes=("bg", "fg"), geometry=Geometry.MASK, ignore_index=255))
    stage_metrics = build_stage_metrics(
        {"cls": cls_task, "seg": seg_task},
        {
            "cls": {
                None: {
                    "acc": MulticlassAccuracy(num_classes=2, ignore_index=-1),
                    "iou": MulticlassJaccardIndex(num_classes=2, ignore_index=-1),
                    "auroc": MulticlassAUROC(num_classes=2, ignore_index=-1),
                }
            },
            "seg": {None: {"iou": MulticlassJaccardIndex(num_classes=2, ignore_index=255)}},
        },
    )
    test_metrics = stage_metrics[Stage.TEST]
    test_metrics.set_sources(("a", "b"))

    out1 = ModelOutput(
        outputs={
            "cls": torch.tensor([[5.0, -5.0], [-5.0, 5.0], [5.0, -5.0]]),
            "seg": torch.tensor(
                [
                    [[[5.0, -5.0]], [[-5.0, 5.0]]],
                    [[[5.0, -5.0]], [[-5.0, 5.0]]],
                    [[[5.0, -5.0]], [[-5.0, 5.0]]],
                ]
            ),
        }
    )
    batch1 = Batch(
        inputs={},
        size=3,
        targets={
            "cls": torch.tensor([0, 1, -1]),
            "seg": torch.tensor([[[0, 1]], [[0, 1]], [[255, 255]]]),
        },
        meta={SOURCE_COLUMN: ["a", "a", "b"]},
    )
    with caplog.at_level("WARNING"):
        for name, task in (("cls", cls_task), ("seg", seg_task)):
            test_metrics.update(name, task, out1, batch1)
        res1 = test_metrics.compute()

    assert float(res1.scalars["test/cls/acc"]) == pytest.approx(1.0)
    assert "test/source/b/cls/acc" not in res1.scalars
    assert "test/source/b/cls/iou" not in res1.scalars
    assert "test/source/b/cls/auroc" not in res1.scalars
    assert "test/source/b/seg/iou" not in res1.scalars

    # Source 'b' receiving labeled data in a later batch must compute normally.
    batch2 = Batch(
        inputs={},
        size=1,
        targets={"cls": torch.tensor([0]), "seg": torch.tensor([[[0, 1]]])},
        meta={SOURCE_COLUMN: ["b"]},
    )
    out2 = ModelOutput(
        outputs={
            "cls": torch.tensor([[5.0, -5.0]]),
            "seg": torch.tensor([[[[5.0, -5.0]], [[-5.0, 5.0]]]]),
        }
    )
    test_metrics.update("cls", cls_task, out2, batch2)
    test_metrics.update("seg", seg_task, out2, batch2)
    res2 = test_metrics.compute()
    assert float(res2.scalars["test/source/b/cls/acc"]) == pytest.approx(1.0)
    assert float(res2.scalars["test/source/b/seg/iou"]) == pytest.approx(1.0)


def test_custom_metric_config_error_propagates_from_per_source_compute() -> None:
    reg_task = RegressionTask(TargetInfo("y", num_outputs=1))
    out = ModelOutput(outputs={"y": torch.tensor([[1.0], [2.0]])})
    batch = Batch(
        inputs={},
        size=2,
        targets={"y": torch.tensor([[1.0], [2.0]])},
        meta={SOURCE_COLUMN: ["a", "b"]},
    )
    broken = build_stage_metrics({"y": reg_task}, {"y": {None: {"bad": _RaisingMetric()}}})[Stage.TEST]
    broken.set_sources(("a", "b"))
    broken.update("y", reg_task, out, batch)
    with pytest.raises(ConfigError, match="broken custom metric"):
        broken.compute()


def test_full_batch_semantics_and_single_predict_call() -> None:
    ref_task = _InputRefRegressionTask(TargetInfo("first", num_outputs=1))
    ref_metrics = build_stage_metrics({"score": ref_task}, {"score": {None: {"mae": MeanAbsoluteError()}}})[Stage.TEST]
    ref_metrics.set_sources(("a", "b"))
    ref_batch = Batch(
        inputs={"ref": torch.tensor([[1.0], [3.0]])},
        size=2,
        targets={"first": torch.tensor([[0.0], [0.0]])},
        meta={SOURCE_COLUMN: ["a", "b"]},
    )
    ref_out = ModelOutput(outputs={"first": torch.tensor([[1.0], [3.0]])})
    ref_metrics.update("score", ref_task, ref_out, ref_batch)
    ref_res = ref_metrics.compute()
    assert float(ref_res.scalars["test/source/a/score/mae"]) == pytest.approx(0.0)
    assert float(ref_res.scalars["test/source/b/score/mae"]) == pytest.approx(0.0)

    inplace_task = _InPlacePredictTask(TargetInfo("cls", classes=("cat", "dog")))
    inplace_metrics = build_stage_metrics(
        {"cls": inplace_task},
        {"cls": {None: {"acc": MulticlassAccuracy(num_classes=2)}}},
    )[Stage.TEST]
    inplace_metrics.set_sources(("a", "b"))
    inplace_out = ModelOutput(outputs={"cls": torch.tensor([[-2.0, 2.0], [2.0, -2.0]])})
    inplace_batch = Batch(
        inputs={},
        size=2,
        targets={"cls": torch.tensor([1, 0])},
        meta={SOURCE_COLUMN: ["a", "b"]},
    )
    inplace_metrics.update("cls", inplace_task, inplace_out, inplace_batch)
    inplace_res = inplace_metrics.compute()
    assert inplace_task.predict_calls == 1
    assert float(inplace_res.scalars["test/cls/acc"]) == pytest.approx(1.0)
    assert float(inplace_res.scalars["test/source/a/cls/acc"]) == pytest.approx(1.0)
    assert float(inplace_res.scalars["test/source/b/cls/acc"]) == pytest.approx(1.0)


def test_bootstrapper_rng_is_isolated_from_per_source_updates() -> None:
    cls_task = ClassificationTask(TargetInfo("cls", classes=("a", "b")))
    declared: dict[str, TaskMetricGroups] = {
        "cls": {
            None: {
                "ci": BootStrapper(
                    MulticlassAccuracy(num_classes=2, average="micro"),
                    num_bootstraps=8,
                    sampling_strategy="multinomial",
                )
            }
        }
    }
    out = ModelOutput(outputs={"cls": torch.tensor([[5.0, -5.0]] * 4)})
    batch = Batch(
        inputs={},
        size=4,
        targets={"cls": torch.tensor([0, 1, 1, 0])},
        meta={SOURCE_COLUMN: ["a", "a", "b", "b"]},
    )

    torch.manual_seed(42)
    single = build_stage_metrics({"cls": cls_task}, declared)[Stage.TEST]
    single.update("cls", cls_task, out, batch)
    single.update("cls", cls_task, out, batch)
    single_res = single.compute()

    torch.manual_seed(42)
    multi = build_stage_metrics({"cls": cls_task}, declared)[Stage.TEST]
    multi.set_sources(("a", "b"))
    multi.update("cls", cls_task, out, batch)
    multi.update("cls", cls_task, out, batch)
    multi_res = multi.compute()

    assert float(multi_res.scalars["test/cls/ci/mean"]) == pytest.approx(float(single_res.scalars["test/cls/ci/mean"]))
    assert float(multi_res.scalars["test/cls/ci/std"]) == pytest.approx(float(single_res.scalars["test/cls/ci/std"]))


def test_single_source_scalar_metric_keeps_per_source_disabled() -> None:
    reg_task = RegressionTask(TargetInfo("y", num_outputs=1))
    stage_metrics = build_stage_metrics({"y": reg_task}, {"y": {None: {"mae": MeanAbsoluteError()}}})
    test_metrics = stage_metrics[Stage.TEST]
    test_metrics.set_sources(("only",))
    test_metrics.update(
        "y",
        reg_task,
        ModelOutput(outputs={"y": torch.tensor([[1.0], [2.0]])}),
        Batch(inputs={}, size=2, targets={"y": torch.tensor([[1.0], [4.0]])}, meta={SOURCE_COLUMN: ["only", "only"]}),
    )
    results = test_metrics.compute()
    assert float(results.scalars["test/y/mae"]) == pytest.approx(1.0)
    assert test_metrics.sources == ()
    assert test_metrics.source_metric_keys() == set()


@pytest.mark.parametrize(
    ("meta", "match"),
    [
        ({}, r"expected sequence meta\['_source'\]"),
        ({SOURCE_COLUMN: ["a"]}, r"length 1, expected batch size 2"),
        ({SOURCE_COLUMN: ["a", "wrong"]}, r"unknown source 'wrong'"),
    ],
)
def test_group_batch_sources_rejects_invalid_source_metadata(meta: dict[str, Any], match: str) -> None:
    reg_task = RegressionTask(TargetInfo("y", num_outputs=1))
    test_metrics = build_stage_metrics({"y": reg_task}, {"y": {None: {"mae": MeanAbsoluteError()}}})[Stage.TEST]
    test_metrics.set_sources(("a", "b"))
    batch = Batch(inputs={}, size=2, targets={"y": torch.tensor([[1.0], [2.0]])}, meta=meta)
    with pytest.raises(DataError, match=match):
        test_metrics.group_batch_sources(batch)


def test_ddp_guard_and_cloned_eval_state_and_slash_source_escaping(caplog: pytest.LogCaptureFixture) -> None:
    reg_task = RegressionTask(TargetInfo("age", num_outputs=1))
    eu_task = RegressionTask(TargetInfo("eu/age", num_outputs=1))
    test_metrics = build_stage_metrics(
        {"age": reg_task, "eu/age": eu_task},
        {
            "age": {None: {"mae": MeanAbsoluteError()}},
            "eu/age": {None: {"mae": MeanAbsoluteError()}},
        },
    )[Stage.TEST]
    test_metrics.set_sources(("web", "web/eu"))
    out = ModelOutput(outputs={"age": torch.tensor([[0.0], [0.0]]), "eu/age": torch.tensor([[0.0], [0.0]])})
    batch = Batch(
        inputs={},
        size=2,
        targets={"age": torch.tensor([[10.0], [30.0]]), "eu/age": torch.tensor([[2.0], [4.0]])},
        meta={SOURCE_COLUMN: ["web", "web/eu"]},
    )
    test_metrics.update("age", reg_task, out, batch)
    test_metrics.update("eu/age", eu_task, out, batch)
    results = test_metrics.compute()

    assert float(results.scalars["test/source/web/age/mae"]) == pytest.approx(10.0)
    assert float(results.scalars["test/source/web%2Feu/age/mae"]) == pytest.approx(30.0)
    assert float(results.scalars["test/source/web/eu/age/mae"]) == pytest.approx(2.0)
    assert results.source_series["test/source/web%2Feu/age/mae"] == ("age/mae", "test/web/eu")
    assert test_metrics.source_metric_entries()["test/source/web%2Feu/age/mae"] == ("web/eu", "age/mae")

    # Cloned source metrics inherit eval() and live attribute mutations from active collections.
    reg_task.set_loss()
    binary_acc = BinaryAccuracy(threshold=0.5)
    module = TrainingModule(
        model=nn.Identity(),
        tasks={"age": reg_task},
        metrics={"age": {None: {"acc": binary_acc}}},
    )
    main_acc = module.metrics[Stage.TEST]["age"][None]["acc"]
    main_acc.threshold = 0.9
    module.eval()
    module._trainer = cast(
        lightning.Trainer,
        SimpleNamespace(
            world_size=1,
            datamodule=SimpleNamespace(split_sources=lambda _stage: ("a", "b")),
        ),
    )
    module.on_test_start()
    cloned = module.metrics[Stage.TEST]._source_collections["age", None]["a"]["acc"]
    assert cloned.threshold == 0.9
    assert cloned.training is False

    # DDP (world_size > 1) disables per-source metrics with one warning.
    module._trainer = cast(
        lightning.Trainer,
        SimpleNamespace(
            world_size=2,
            datamodule=SimpleNamespace(split_sources=lambda _stage: ("a", "b")),
        ),
    )
    with caplog.at_level("WARNING"):
        module.on_test_start()
    assert module.metrics[Stage.TEST].sources == ()
    assert "world_size=2" in caplog.text


class _PublicMetricInputsOverrideTask(RegressionTask):
    def metric_inputs(
        self,
        model_output: ModelOutput,
        batch: Batch,
        stage: Stage,
        *,
        view: str | None = None,
    ) -> MetricInputs | None:
        del stage, view
        return MetricInputs(model_output.outputs[self.name] + 2.0, batch.targets[self.name])


class _RandomComputeMetric(Metric):
    dummy: Tensor

    def __init__(self) -> None:
        super().__init__()
        self.add_state("dummy", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def update(self, preds: Tensor, target: Tensor) -> None:
        self.dummy += (preds - target).sum() * 0.0

    def compute(self) -> Tensor:
        return torch.rand(())


def test_public_metric_inputs_override_is_preserved_on_val_and_multi_source_test() -> None:
    task = _PublicMetricInputsOverrideTask(TargetInfo("y", num_outputs=1))
    stage_metrics = build_stage_metrics({"y": task}, {"y": {None: {"mae": MeanAbsoluteError()}}})
    out = ModelOutput(outputs={"y": torch.tensor([[0.5], [0.5]])})
    batch = Batch(
        inputs={},
        size=2,
        targets={"y": torch.tensor([[0.0], [0.0]])},
        meta={SOURCE_COLUMN: ["a", "b"]},
    )

    val_metrics = stage_metrics[Stage.VAL]
    val_metrics.update("y", task, out, batch)
    assert float(val_metrics.compute().scalars["val/y/mae"]) == pytest.approx(2.5)

    test_metrics = stage_metrics[Stage.TEST]
    test_metrics.set_sources(("a", "b"))
    test_metrics.update("y", task, out, batch)
    test_res = test_metrics.compute()
    assert float(test_res.scalars["test/y/mae"]) == pytest.approx(2.5)
    assert float(test_res.scalars["test/source/a/y/mae"]) == pytest.approx(2.5)
    assert float(test_res.scalars["test/source/b/y/mae"]) == pytest.approx(2.5)


def test_per_source_compute_does_not_perturb_overall_random_compute() -> None:
    reg_task = RegressionTask(TargetInfo("y", num_outputs=1))
    declared: dict[str, TaskMetricGroups] = {
        "y": {None: {"first": _RandomComputeMetric(), "second": _RandomComputeMetric()}}
    }
    out = ModelOutput(outputs={"y": torch.tensor([[1.0], [2.0]])})
    batch = Batch(
        inputs={},
        size=2,
        targets={"y": torch.tensor([[1.0], [2.0]])},
        meta={SOURCE_COLUMN: ["a", "b"]},
    )

    torch.manual_seed(123)
    single = build_stage_metrics({"y": reg_task}, declared)[Stage.TEST]
    single.update("y", reg_task, out, batch)
    single_res = single.compute()

    torch.manual_seed(123)
    multi = build_stage_metrics({"y": reg_task}, declared)[Stage.TEST]
    multi.set_sources(("a", "b"))
    multi.update("y", reg_task, out, batch)
    multi_res = multi.compute()

    assert float(multi_res.scalars["test/y/first"]) == pytest.approx(float(single_res.scalars["test/y/first"]))
    assert float(multi_res.scalars["test/y/second"]) == pytest.approx(float(single_res.scalars["test/y/second"]))
