"""Meaning of native TorchMetrics outputs."""

from typing import Literal

import pytest
import torch
from torchmetrics import Metric, MetricCollection
from torchmetrics import classification as tm
from torchmetrics.wrappers import ClasswiseWrapper

from mlfw.core import Matrix
from mlfw.metrics.results import class_series_names, convert_native_plot, is_native_plot

CLASSES = ("red", "green", "blue")


@pytest.mark.parametrize("kind", ["Multiclass", "Multilabel"])
@pytest.mark.parametrize("metric", ["F1Score", "JaccardIndex", "AUROC", "AveragePrecision", "Specificity"])
def test_class_series_use_the_fitted_order(kind: str, metric: str) -> None:
    member: Metric = getattr(tm, kind + metric)(3, average="none")
    scores = torch.eye(3)
    target = torch.arange(3) if kind == "Multiclass" else scores.long()
    values = member(scores, target)
    torch.testing.assert_close(values, torch.ones(3))
    assert class_series_names(member, values, CLASSES) == CLASSES


def test_vector_length_alone_does_not_identify_classes() -> None:
    samplewise = tm.MulticlassF1Score(3, average="macro", multidim_average="samplewise")
    values = samplewise(torch.eye(3).unsqueeze(-1), torch.arange(3).unsqueeze(-1))
    assert values.shape == (3,)
    assert class_series_names(samplewise, values, CLASSES) is None
    metric = tm.MulticlassF1Score(3, average=None)
    assert class_series_names(metric, values, None) is None
    assert class_series_names(metric, values[:2], CLASSES) is None
    assert class_series_names(metric, values[:2], CLASSES[:2]) is None
    assert class_series_names(tm.MultilabelLogAUC(3), values, CLASSES) is None
    assert class_series_names(ClasswiseWrapper(metric), values, CLASSES) is None


def test_pr_retains_endpoints() -> None:
    metrics = MetricCollection(
        {"pr": tm.PrecisionRecallCurve(task="binary"), "roc": tm.BinaryROC()}, compute_groups=False
    )
    metrics.update(torch.tensor([0.1, 0.4, 0.6, 0.9]), torch.tensor([0, 1, 0, 1]))
    values = metrics.compute()
    assert len(values["pr"][2]) == 4
    pr = convert_native_plot(metrics["pr"], values["pr"], CLASSES[:2])
    roc = convert_native_plot(metrics["roc"], values["roc"], None)
    assert isinstance(pr, dict) and isinstance(roc, dict)
    assert list(pr) == ["green"] and list(roc) == ["1"]
    assert (pr["green"].xaxis, pr["green"].yaxis) == ("Recall", "Precision")
    torch.testing.assert_close(pr["green"].x, torch.tensor([1, 1, 0.5, 0.5, 0.0]))
    torch.testing.assert_close(pr["green"].y, torch.tensor([0.5, 2 / 3, 0.5, 1, 1]))
    line = roc["1"]
    assert (line.xaxis, line.yaxis) == ("False Positive Rate", "True Positive Rate")
    assert (line.x[0], line.y[0], line.x[-1], line.y[-1]) == (0, 0, 1, 1)


@pytest.mark.parametrize("normalize", [None, "true"])
def test_confusion_rows_are_targets(normalize: Literal["true"] | None) -> None:
    metric = tm.BinaryConfusionMatrix(normalize=normalize)
    values = metric(torch.tensor([0, 1, 1]), torch.tensor([0, 0, 1]))
    matrix = convert_native_plot(metric, values, CLASSES[:2])
    assert isinstance(matrix, Matrix)
    assert (matrix.xaxis, matrix.yaxis) == ("Predicted", "True")
    assert matrix.xlabels == matrix.ylabels == CLASSES[:2]
    assert matrix.values.tolist() == ([[1, 1], [0, 1]] if normalize is None else [[0.5, 0.5], [0, 1]])


@pytest.mark.parametrize(
    "average,thresholds", [(None, None), (None, 4), ("micro", None), ("macro", None), ("macro", 4)]
)
@pytest.mark.parametrize("kind", ["MulticlassROC", "MulticlassPrecisionRecallCurve"])
def test_multiclass_lines_keep_native_points(kind: str, average: str | None, thresholds: int | None) -> None:
    metric = getattr(tm, kind)(3, average=average, thresholds=thresholds)
    scores = torch.tensor([[0.5, 0.4, 0.1], [0.1, 0.8, 0.1], [0.2, 0.2, 0.6]])
    result = metric(scores, torch.arange(3))
    lines = convert_native_plot(metric, result, CLASSES)
    assert isinstance(lines, dict)
    assert tuple(lines) == (CLASSES if average is None else (average,))
    if average is None and thresholds is None:
        assert [len(line.x) for line in lines.values()] == [4, 4, 3]
    for index, line in enumerate(lines.values()):
        first, second = result[:2] if average else (result[0][index], result[1][index])
        x, y = (first, second) if kind == "MulticlassROC" else (second, first)
        torch.testing.assert_close(line.x, x, equal_nan=True)
        torch.testing.assert_close(line.y, y, equal_nan=True)
    if average is None and thresholds is None and kind == "MulticlassROC":
        torch.testing.assert_close(lines["red"].x, torch.tensor([0.0, 0.0, 0.5, 1.0]))
        torch.testing.assert_close(lines["red"].y, torch.tensor([0.0, 1.0, 1.0, 1.0]))
    if average is None and thresholds == 4 and kind == "MulticlassPrecisionRecallCurve":
        torch.testing.assert_close(lines["red"].x, torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0]))
        torch.testing.assert_close(
            lines["red"].y, torch.tensor([1 / 3, 1.0, torch.nan, torch.nan, 1.0]), equal_nan=True
        )


def test_multilabel_results_are_named_by_label_and_binary_outcome() -> None:
    scores = torch.tensor([[0.8, 0.7], [0.1, 0.9]])
    targets = torch.tensor([[1, 0], [0, 1]])
    metric = tm.MultilabelConfusionMatrix(2)
    matrices = convert_native_plot(metric, metric(scores, targets), CLASSES[:2])
    assert isinstance(matrices, dict)
    assert matrices["red"].values.tolist() == [[1, 0], [0, 1]]
    assert matrices["green"].values.tolist() == [[0, 1], [0, 1]]
    assert matrices["green"].xlabels == matrices["green"].ylabels == ("negative", "positive")
    for curve in (tm.MultilabelROC(2), tm.MultilabelPrecisionRecallCurve(2)):
        lines = convert_native_plot(curve, curve(scores, targets), CLASSES)
        assert isinstance(lines, dict)
        assert tuple(lines) == ("0", "1")


def test_binary_mask_curve_excludes_ignored_pixels() -> None:
    metric = tm.BinaryPrecisionRecallCurve(ignore_index=255)
    result = metric(torch.tensor([[[0.9, 0.3, 0.8]]]), torch.tensor([[[255, 0, 1]]]))
    lines = convert_native_plot(metric, result, None)
    assert isinstance(lines, dict)
    torch.testing.assert_close(lines["1"].x, torch.tensor([1.0, 1.0, 0.0]))
    torch.testing.assert_close(lines["1"].y, torch.tensor([0.5, 1.0, 1.0]))


def test_native_plot_detection_does_not_match_names_or_subclasses() -> None:
    class BinaryROC(tm.BinaryROC):
        pass

    for metric in (BinaryROC(), tm.BinaryAUROC(), tm.MulticlassJaccardIndex(3, average=None)):
        assert not is_native_plot(metric)
        value = object()
        assert convert_native_plot(metric, value, None) is value
