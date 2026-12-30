"""Interpret each metric once, preserving its name, class order and coordinate semantics."""

import logging
from collections.abc import Callable, Iterator, Mapping
from dataclasses import replace
from typing import Any

import torch
from torch import Tensor
from torchmetrics import Metric
from torchmetrics import classification as tm

from mlfw.core import ConfigError, Curve, DataError, Matrix

log = logging.getLogger(__name__)


class MetricResults:
    """Collect and validate a full pass before any of its metrics are published."""

    def __init__(self, reserved: set[str]) -> None:
        self._used = reserved.copy()
        self.scalars: dict[str, Tensor | float] = {}
        self.class_series: dict[str, tuple[str, str]] = {}
        self.source_series: dict[str, tuple[str, str]] = {}
        self._curves: list[tuple[str, str, Curve]] = []
        self._matrices: list[tuple[str, Matrix]] = []
        self.first_chart: str | None = None

    @property
    def scalar_series(self) -> dict[str, tuple[str, str]]:
        """Combined ``(chart_title, series_name)`` routes for expanded class and per-source scalars."""
        return {**self.class_series, **self.source_series}

    def _reserve(self, key: str) -> None:
        if key in self._used:
            raise ConfigError(f"Duplicate logged metric key '{key}'.")
        self._used.add(key)

    def _add_scalars(
        self,
        path: str,
        entries: Mapping[str | None, Any],
        *,
        series_title: str | None = None,
        series_name: str | None = None,
    ) -> list[tuple[str, str]]:
        added: list[tuple[str, str]] = []
        for name, value in entries.items():
            key = f"{path}/{name}" if name else path
            self._reserve(key)
            self.scalars[key] = value
            if series_title is not None and series_name is not None:
                title = f"{series_title}/{name}" if name else series_title
                self.source_series[key] = (title, series_name)
                added.append((key, title))
        return added

    def collect(self, path: str, metric: Metric, *, classes: tuple[str, ...] | None) -> bool:
        """Compute and expand one named metric; return ``True`` when scalar output(s) were recorded."""
        raw = metric.compute()
        result = convert_native_plot(metric, raw, classes)
        if isinstance(result, Tensor) and result.ndim == 1:
            self._add_vector(path, result, class_series_names(metric, result, classes))
            return False

        entries = _named_entries(path, result)
        if all(_is_scalar(value) for value in entries.values()):
            self._add_scalars(path, entries)
            return True

        if all(isinstance(value, Curve) for value in entries.values()):
            self._reserve(path)
            for name, curve in entries.items():
                _validate_curve(curve, path=path)
                self._curves.append((path, name or "value", curve))
        elif all(isinstance(value, Matrix) for value in entries.values()):
            for name, matrix in entries.items():
                title = f"{path}/{name}" if name else path
                self._reserve(title)
                _validate_matrix(matrix, path=title)
                self._matrices.append((title, matrix))
        elif isinstance(result, Mapping):
            raise ConfigError(f"Metric '{path}' must return only scalars, only curves or only matrices.")
        else:
            raise ConfigError(
                f"Metric '{path}' returned {_describe(raw)}. Expected a real scalar, vector, Curve, Matrix "
                "or a mapping of named scalars, curves or matrices."
            )
        if self.first_chart is None:
            self.first_chart = f"Metric '{path}' ({_describe(raw)})"
        return False

    def collect_scalars(
        self,
        path: str,
        metric: Metric,
        *,
        series_title: str,
        series_name: str,
    ) -> list[tuple[str, str]]:
        """Compute one per-source metric and return ``(logged_key, metric_path)`` pairs for scalar outputs."""
        if is_native_plot(metric):
            return []
        try:
            raw = metric.compute()
        except DataError as exc:
            log.warning("Skipping per-source metric '%s': %s", path, exc)
            return []
        if isinstance(raw, Tensor) and raw.ndim != 0:
            return []
        entries = _named_entries(path, raw)
        if not all(_is_scalar(value) for value in entries.values()):
            return []
        return self._add_scalars(path, entries, series_title=series_title, series_name=series_name)

    def _add_vector(self, path: str, result: Tensor, names: tuple[str, ...] | None) -> None:
        if not _real_tensor(result, 1):
            raise ConfigError(f"Metric '{path}' requires a nonempty real vector.")
        for index, value in enumerate(result):
            key = f"{path}_{index}"
            self._reserve(key)
            self.scalars[key] = value
            if names is not None:
                self.class_series[key] = (path, names[index])

    def prepared_curves(self) -> Iterator[tuple[str, str, Curve]]:
        """Move coordinates to CPU once per line and remove undefined points in pairs."""
        for title, series, curve in self._curves:
            x, y = curve.x.detach().cpu(), curve.y.detach().cpu()
            valid = torch.isfinite(x) & torch.isfinite(y)
            if not valid.any():
                log.warning("Skipping undefined curve '%s' series '%s'.", title, series)
                continue
            if not valid.all():
                x, y = x[valid], y[valid]
            yield title, series, replace(curve, x=x, y=y)

    def prepared_matrices(self) -> Iterator[tuple[str, Matrix]]:
        """Share a detached CPU matrix across destinations."""
        for title, matrix in self._matrices:
            yield title, replace(matrix, values=matrix.values.detach().cpu())


def matches_metric_key(key: str, path: str) -> bool:
    """Return whether a logged key belongs to a metric at ``stage/task/alias``."""
    if key == path or key.startswith(f"{path}/"):
        return True
    base, _, index = key.rpartition("_")
    return base == path and index.isdecimal()


def _named_entries(path: str, result: object) -> Mapping[str | None, Any]:
    """A missing field name denotes a single result published under the metric alias."""
    if not isinstance(result, Mapping):
        return {None: result}
    if not result or any(not isinstance(key, str) or not key.strip() for key in result):
        raise ConfigError(f"Metric '{path}' must return a nonempty mapping with named fields.")
    return result


def _describe(value: object) -> str:
    if isinstance(value, Tensor):
        return f"{value.dtype} tensor with shape {tuple(value.shape)}"
    return type(value).__name__


def _is_scalar(value: object) -> bool:
    return type(value) in (float, int) or _real_tensor(value, 0)


def class_series_names(metric: Metric, result: object, classes: tuple[str, ...] | None) -> tuple[str, ...] | None:
    """Return fitted names only for a global, unreduced vector ordered by class or label."""
    if classes is None or not isinstance(result, Tensor) or result.shape != (len(classes),):
        return None
    if (
        getattr(metric, "average", "unknown") not in (None, "none")
        or getattr(metric, "multidim_average", "global") != "global"
    ):
        return None
    if metric.plot_legend_name == "Class" and getattr(metric, "num_classes", None) == len(classes):
        return classes
    if metric.plot_legend_name == "Label" and getattr(metric, "num_labels", None) == len(classes):
        return classes
    return None


def _real_tensor(value: object, ndim: int) -> bool:
    return (
        isinstance(value, Tensor)
        and value.ndim == ndim
        and value.numel() > 0
        and not value.is_complex()
        and value.dtype != torch.bool
    )


def _validate_axes(xaxis: str, yaxis: str, path: str) -> None:
    if any(not isinstance(axis, str) or not axis.strip() for axis in (xaxis, yaxis)):
        raise ConfigError(f"Metric '{path}' requires nonblank xaxis and yaxis titles.")


def _validate_curve(curve: Curve, *, path: str) -> None:
    _validate_axes(curve.xaxis, curve.yaxis, path)
    if not _real_tensor(curve.x, 1) or not _real_tensor(curve.y, 1):
        raise ConfigError(f"Metric '{path}' requires nonempty real 1-D tensors for x and y.")
    if curve.x.shape != curve.y.shape:
        raise ConfigError(f"Metric '{path}' has {len(curve.x)} X and {len(curve.y)} Y coordinates.")


def _validate_matrix(matrix: Matrix, *, path: str) -> None:
    _validate_axes(matrix.xaxis, matrix.yaxis, path)
    if not _real_tensor(matrix.values, 2):
        raise ConfigError(f"Metric '{path}' requires a nonempty real 2-D matrix.")
    rows, columns = matrix.values.shape
    for name, labels, size in (("xlabels", matrix.xlabels, columns), ("ylabels", matrix.ylabels, rows)):
        if labels is not None and (
            not isinstance(labels, tuple)
            or len(labels) != size
            or any(not isinstance(label, str) or not label.strip() for label in labels)
        ):
            raise ConfigError(f"Metric '{path}' expected {size} {name}, got {labels!r}.")


def is_native_plot(metric: object) -> bool:
    """Identify native plots after TorchMetrics has resolved the task-specific constructor."""
    return type(metric) in _PLOT_CONVERTERS


def convert_native_plot(metric: Metric, result: object, classes: tuple[str, ...] | None) -> object:
    """Use all returned points. PR includes an endpoint without a threshold."""
    convert = _PLOT_CONVERTERS.get(type(metric))
    return convert(metric, result, classes) if convert else result


def validate_curve_options(metric: object, *, path: str) -> None:
    """TorchMetrics 1.9 can silently produce a matrix for a fixed-grid multiclass micro ROC."""
    if type(metric) is not tm.MulticlassROC and type(metric) is not tm.MulticlassPrecisionRecallCurve:
        return
    if metric.average == "micro" and metric.thresholds is not None:
        raise ConfigError(
            f"{path}: multiclass micro curves with fixed thresholds are unreliable in TorchMetrics. "
            "Omit thresholds for exact micro if memory permits, or use per-class or macro curves."
        )


def _labels(count: int, classes: tuple[str, ...] | None) -> tuple[str, ...]:
    return classes if classes is not None and len(classes) == count else tuple(map(str, range(count)))


def _curves(
    metric: Metric,
    x: Tensor | list[Tensor],
    y: Tensor | list[Tensor],
    classes: tuple[str, ...] | None,
    *,
    xaxis: str,
    yaxis: str,
) -> dict[str, Curve]:
    if isinstance(x, Tensor) and isinstance(y, Tensor) and x.ndim == 1:
        name = getattr(metric, "average", None) or _labels(2, classes)[1]
        return {name: Curve(x=x, y=y, xaxis=xaxis, yaxis=yaxis)}
    return {
        label: Curve(x=xs, y=ys, xaxis=xaxis, yaxis=yaxis)
        for label, xs, ys in zip(_labels(len(x), classes), x, y, strict=True)
    }


def _roc(metric: Metric, result: Any, classes: tuple[str, ...] | None) -> dict[str, Curve]:
    false_positive_rate, true_positive_rate, _ = result
    return _curves(
        metric,
        false_positive_rate,
        true_positive_rate,
        classes,
        xaxis="False Positive Rate",
        yaxis="True Positive Rate",
    )


def _precision_recall(metric: Metric, result: Any, classes: tuple[str, ...] | None) -> dict[str, Curve]:
    precision, recall, _ = result
    return _curves(metric, recall, precision, classes, xaxis="Recall", yaxis="Precision")


def _confusion(metric: Metric, result: Tensor, classes: tuple[str, ...] | None) -> Matrix | dict[str, Matrix]:
    if isinstance(metric, tm.MultilabelConfusionMatrix):
        labels = ("negative", "positive")
        return {
            name: Matrix(values=values, xaxis="Predicted", yaxis="True", xlabels=labels, ylabels=labels)
            for name, values in zip(_labels(len(result), classes), result, strict=True)
        }
    names = _labels(len(result), classes)
    return Matrix(values=result, xaxis="Predicted", yaxis="True", xlabels=names, ylabels=names)


# Add native TorchMetrics plot types here. Project metrics return Curve or Matrix directly.
# AUROC and Jaccard inherit from plot metrics but return scalars or vectors. Match exact types.
_PLOT_CONVERTERS: dict[type, Callable[[Metric, Any, tuple[str, ...] | None], object]] = {
    tm.BinaryROC: _roc,
    tm.MulticlassROC: _roc,
    tm.MultilabelROC: _roc,
    tm.BinaryPrecisionRecallCurve: _precision_recall,
    tm.MulticlassPrecisionRecallCurve: _precision_recall,
    tm.MultilabelPrecisionRecallCurve: _precision_recall,
    tm.BinaryConfusionMatrix: _confusion,
    tm.MulticlassConfusionMatrix: _confusion,
    tm.MultilabelConfusionMatrix: _confusion,
}
