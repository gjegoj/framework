"""Unit tests for RegressionTask (scalar 1-output and multi-output)."""

import pytest
import torch
from torch import nn
from torchmetrics.regression import MeanAbsoluteError, R2Score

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
from mlfw.tasks import RegressionTask


def test_regression_task_scalar_aligns_1d_and_2d_targets_without_broadcasting_bug() -> None:
    info = TargetInfo(name="age", num_outputs=1)
    task = RegressionTask(name="age", target_info=info)

    assert CATALOG.registry("tasks").get("regression") is RegressionTask
    assert task.prediction_info(info) == TensorInfo(layout=Layout.GLOBAL, channels=1)
    assert task.metric_context(info) == {"num_outputs": 1}

    preds = torch.tensor([[1.0], [3.0], [5.0]], requires_grad=True)
    targets_1d = torch.tensor([1.0, 2.0, 5.0])
    # Exact MSE is ((0)^2 + (1)^2 + (0)^2) / 3 = 1/3 (silent (3,1)-(3,) broadcasting would give much larger value).
    res = task.compute(ModelOutput(outputs={"age": preds}), Batch(inputs={}, targets={"age": targets_1d}), Stage.TRAIN)
    assert torch.isclose(res.loss, torch.tensor(1.0 / 3.0))
    res.loss.backward()

    # 2D (B, 1) target also works directly.
    res_2d = task.compute(
        ModelOutput(outputs={"age": preds.detach()}),
        Batch(inputs={}, targets={"age": targets_1d.unsqueeze(1)}),
        Stage.VAL,
    )
    assert torch.isclose(res_2d.loss, torch.tensor(1.0 / 3.0))

    # Real TorchMetrics MAE and R2Score work with metric_context + metric_inputs.
    mae = MeanAbsoluteError(**task.metric_context(info))
    r2 = R2Score()
    pair = task.metric_inputs(
        ModelOutput(outputs={"age": preds.detach()}), Batch(inputs={}, targets={"age": targets_1d}), Stage.VAL
    )
    assert pair is not None
    mae.update(*pair)
    r2.update(*pair)
    assert mae.compute().item() == pytest.approx(1.0 / 3.0, abs=1e-5)
    assert torch.isfinite(r2.compute())

    # predict() keeps stable (B, D) output shape.
    assert task.predict(preds).shape == (3, 1)


def test_regression_task_multi_output_and_validation() -> None:
    info = TargetInfo(name="coords", num_outputs=3)
    task = RegressionTask(name="coords", target_info=info, loss=nn.L1Loss())

    assert task.prediction_info(info) == TensorInfo(layout=Layout.GLOBAL, channels=3)
    preds = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    targets = torch.tensor([[1.0, 3.0, 3.0], [2.0, 5.0, 6.0]])
    res = task.compute(ModelOutput(outputs={"coords": preds}), Batch(inputs={}, targets={"coords": targets}), Stage.VAL)
    assert torch.isclose(res.loss, nn.L1Loss()(preds, targets))

    mae = MeanAbsoluteError(**task.metric_context(info))
    pair = task.metric_inputs(
        ModelOutput(outputs={"coords": preds}), Batch(inputs={}, targets={"coords": targets}), Stage.VAL
    )
    assert pair is not None
    mae.update(*pair)
    assert mae.compute().shape == (3,)

    with pytest.raises(ConfigError, match="without classes"):
        RegressionTask(name="bad", target_info=TargetInfo(name="bad", classes=("a", "b"), num_outputs=2))
    with pytest.raises(ConfigError, match="num_outputs"):
        RegressionTask(name="bad", target_info=TargetInfo(name="bad"))
    with pytest.raises(ConfigError, match="global"):
        RegressionTask(name="bad", target_info=TargetInfo(name="bad", geometry=Geometry.MASK, num_outputs=1))
    with pytest.raises(ModelError, match="target shape"):
        task.compute(
            ModelOutput(outputs={"coords": preds}),
            Batch(inputs={}, targets={"coords": torch.zeros(2)}),
            Stage.TRAIN,
        )
