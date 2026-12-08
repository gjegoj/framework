"""Tests for native metric resolution across classification, regression, and segmentation."""

import torch
from torchmetrics.classification import BinaryJaccardIndex, MulticlassAccuracy
from torchmetrics.regression import MeanAbsoluteError, MeanSquaredError, R2Score
from torchmetrics.segmentation import DiceScore

import mlfw.metrics  # noqa: F401
from mlfw.core import CATALOG


def test_metrics_resolve_from_torchmetrics_fallbacks() -> None:
    registry = CATALOG.registry("metrics")

    assert isinstance(registry.get("MulticlassAccuracy")(num_classes=3), MulticlassAccuracy)
    assert isinstance(registry.get("BinaryJaccardIndex")(ignore_index=255), BinaryJaccardIndex)
    assert isinstance(registry.get("MeanAbsoluteError")(num_outputs=2), MeanAbsoluteError)
    assert isinstance(registry.get("MeanSquaredError")(), MeanSquaredError)
    assert isinstance(registry.get("R2Score")(), R2Score)

    dice = registry.get("DiceScore")(num_classes=3, input_format="mixed")
    assert isinstance(dice, DiceScore)
    mask = torch.tensor([[[0, 1], [2, 0]]])
    logits = torch.full((1, 3, 2, 2), -10.0)
    logits.scatter_(1, mask.unsqueeze(1), 10.0)
    dice.update(logits, mask)
    assert dice.compute().item() == 1.0
    assert {"num_classes", "num_labels", "num_outputs", "ignore_index"} <= set(registry.injected_params)
