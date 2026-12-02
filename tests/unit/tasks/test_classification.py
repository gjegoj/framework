"""Tests for the classification objective."""

import pytest
import torch
from torch import nn

from mlfw.core import CATALOG, Batch, ConfigError, Stage, TargetInfo
from mlfw.tasks import ClassificationObjective


def test_classification_objective_derives_head_width_and_uses_native_cross_entropy() -> None:
    objective = ClassificationObjective(name="breed")
    outputs = {"breed": torch.tensor([[2.0, 0.0, -1.0], [0.0, 3.0, 1.0]], requires_grad=True)}
    targets = torch.tensor([0, 1])

    result = objective.compute(outputs, Batch(inputs={}, targets={"breed": targets}), Stage.TRAIN)

    assert objective.out_features(TargetInfo(name="breed", num_classes=3)) == 3
    assert torch.allclose(result.loss, nn.CrossEntropyLoss()(outputs["breed"], targets))
    assert result.loss.requires_grad


def test_classification_objective_requires_known_class_count() -> None:
    with pytest.raises(ConfigError, match="num_classes"):
        ClassificationObjective(name="breed").out_features(TargetInfo(name="breed"))


def test_classification_objective_reads_its_named_output_and_target() -> None:
    objective = ClassificationObjective(name="breed", loss=nn.CrossEntropyLoss())
    outputs = {"other": torch.tensor([[100.0, 0.0]]), "breed": torch.tensor([[0.0, 2.0]])}

    result = objective.compute(outputs, Batch(inputs={}, targets={"breed": torch.tensor([1])}), Stage.VAL)

    assert torch.allclose(result.loss, nn.CrossEntropyLoss()(outputs["breed"], torch.tensor([1])))
    assert CATALOG.registry("tasks").get("classification") is ClassificationObjective
