"""Tests for native metric resolution."""

from torchmetrics.classification import MulticlassAccuracy

import mlfw.metrics  # noqa: F401
from mlfw.core import CATALOG


def test_accuracy_resolves_from_torchmetrics_fallback() -> None:
    factory = CATALOG.registry("metrics").get("MulticlassAccuracy")

    metric = factory(num_classes=3)

    assert isinstance(metric, MulticlassAccuracy)
