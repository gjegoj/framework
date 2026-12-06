"""Tests for the classification objective."""

import pytest
import torch
from torch import nn

from mlfw.core import CATALOG, Batch, ConfigError, Layout, ModelOutput, Stage, TargetInfo, TensorInfo
from mlfw.tasks import ClassificationObjective


def test_classification_objective_derives_head_width_and_uses_native_cross_entropy() -> None:
    objective = ClassificationObjective(name="breed")
    outputs = {"breed": torch.tensor([[2.0, 0.0, -1.0], [0.0, 3.0, 1.0]], requires_grad=True)}
    targets = torch.tensor([0, 1])

    result = objective.compute(ModelOutput(outputs=outputs), Batch(inputs={}, targets={"breed": targets}), Stage.TRAIN)

    assert objective.prediction_info(TargetInfo(name="breed", classes=("a", "b", "c"))) == TensorInfo(
        layout=Layout.GLOBAL, channels=3
    )
    assert torch.allclose(result.loss, nn.CrossEntropyLoss()(outputs["breed"], targets))
    assert result.loss.requires_grad


def test_classification_objective_requires_known_class_count() -> None:
    with pytest.raises(ConfigError, match="num_classes"):
        ClassificationObjective(name="breed").prediction_info(TargetInfo(name="breed"))


def test_classification_objective_reads_its_named_output_and_target() -> None:
    objective = ClassificationObjective(name="breed", loss=nn.CrossEntropyLoss())
    outputs = {"other": torch.tensor([[100.0, 0.0]]), "breed": torch.tensor([[0.0, 2.0]])}

    result = objective.compute(
        ModelOutput(outputs=outputs), Batch(inputs={}, targets={"breed": torch.tensor([1])}), Stage.VAL
    )

    assert torch.allclose(result.loss, nn.CrossEntropyLoss()(outputs["breed"], torch.tensor([1])))
    assert CATALOG.registry("tasks").get("classification") is ClassificationObjective


def test_classification_objective_exposes_metric_context_and_inputs() -> None:
    objective = ClassificationObjective(name="breed")
    info = TargetInfo(name="breed", classes=("a", "b", "c"))
    logits = torch.tensor([[1.0, 2.0, 3.0]])
    targets = torch.tensor([2])
    model_output = ModelOutput(outputs={"breed": logits})
    batch = Batch(inputs={}, targets={"breed": targets}, size=1)

    assert objective.metric_context(info) == {"num_classes": 3}
    pair = objective.metric_inputs(model_output, batch)
    assert pair is not None
    assert torch.equal(pair[0], logits)
    assert torch.equal(pair[1], targets)
