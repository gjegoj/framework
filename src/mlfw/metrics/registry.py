"""Native TorchMetrics component registry."""

from __future__ import annotations

from typing import Any

from torchmetrics import Metric

from mlfw.core import CATALOG, Category, Registry


def _is_torchmetric(obj: Any) -> bool:
    return isinstance(obj, type) and issubclass(obj, Metric) and obj is not Metric


metric_registry: Registry[Metric] = CATALOG.registry(
    Category.METRICS,
    fallback_modules=(
        "torchmetrics",
        "torchmetrics.classification",
        "torchmetrics.regression",
        "torchmetrics.segmentation",
    ),
    fallback_filter=_is_torchmetric,
    injected_params=("num_classes", "num_labels", "num_outputs", "ignore_index"),
)
