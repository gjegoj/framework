"""Unit tests for RegressionTask (scalar 1-output and multi-output)."""

import math
from typing import Any

import pytest
import torch
from torch import nn
from torchmetrics.classification import MulticlassAccuracy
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
from mlfw.losses import CompositeLoss, ExpectationLoss, HLGaussLoss, TwoHotLoss
from mlfw.tasks import BinnedRegressionTask, RegressionTask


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
    with pytest.raises(ConfigError, match="no named metric views"):
        task.metric_context(info, view="bins")
    with pytest.raises(ConfigError, match="no named metric views"):
        task.metric_inputs(
            ModelOutput(outputs={"coords": preds}),
            Batch(inputs={}, targets={"coords": targets}),
            Stage.VAL,
            view="bins",
        )


def test_binned_regression_acceptance_pins_hl_gauss_predict_expectation_mae_and_bins_view() -> None:
    info = TargetInfo(name="age", num_outputs=1, value_range=(0.0, 100.0))
    task = BinnedRegressionTask(name="age", target_info=info, num_bins=21)

    assert CATALOG.registry("tasks").get("binned_regression") is BinnedRegressionTask
    assert task.metric_views == ("bins",)
    assert task.prediction_info(info) == TensorInfo(layout=Layout.GLOBAL, channels=21)
    assert isinstance(task.loss, HLGaussLoss)
    assert task.metric_context(info) == {"num_outputs": 1}
    assert task.metric_context(info, view="bins") == {"num_classes": 21}

    # Build logits whose softmax reproduces the exact HL-Gauss distribution for y = 0.0.
    edges = torch.linspace(-2.5, 102.5, 22, dtype=torch.float64)
    z = (edges - 0.0) / (math.sqrt(2.0) * 3.75)
    q_hl = (torch.erf(z[1:]) - torch.erf(z[:-1])).clamp_min(0.0)
    q_hl = (q_hl / q_hl.sum()).to(torch.float32)
    logits = torch.log(q_hl.clamp_min(1e-12)).unsqueeze(0)
    target = torch.tensor([0.0])

    # 1. predict() returns ~1.84395 in float32.
    predicted = task.predict(logits)
    assert predicted.dtype is torch.float32
    assert predicted.shape == (1, 1)
    assert predicted.item() == pytest.approx(1.84395, abs=1e-3)

    # 2. ExpectationLoss(L1) compares against exact y = 0.0 -> ~1.84395.
    exp_loss = ExpectationLoss(bin_centers=task.loss_context(info)["bin_centers"], distance=nn.L1Loss())
    assert exp_loss(logits, target).item() == pytest.approx(1.84395, abs=1e-3)

    # 3. Default regression MAE compares against exact y = 0.0 -> ~1.84395.
    model_output = ModelOutput(outputs={"age": logits})
    batch = Batch(inputs={}, targets={"age": target})
    mae = MeanAbsoluteError(**task.metric_context(info))
    reg_pair = task.metric_inputs(model_output, batch, Stage.VAL)
    assert reg_pair is not None
    mae.update(*reg_pair)
    assert mae.compute().item() == pytest.approx(1.84395, abs=1e-3)

    # 4. view="bins" yields nearest bin index 0 and works with MulticlassAccuracy.
    bins_pair = task.metric_inputs(model_output, batch, Stage.VAL, view="bins")
    assert bins_pair is not None
    bin_logits, bin_target = bins_pair
    assert bin_logits.shape == (1, 21)
    assert bin_target.tolist() == [0]
    acc = MulticlassAccuracy(average="micro", **task.metric_context(info, view="bins"))
    acc.update(bin_logits, bin_target)
    assert acc.compute().item() == pytest.approx(1.0)


def test_binned_regression_multi_output_and_composite_loss() -> None:
    info = TargetInfo(name="pose", num_outputs=3, value_range=(-90.0, 90.0))
    task = BinnedRegressionTask(name="pose", target_info=info, num_bins=19)
    centers = task.loss_context(info)["bin_centers"]
    assert task.prediction_info(info) == TensorInfo(layout=Layout.GLOBAL, channels=57)

    composite = CompositeLoss(
        losses={"two_hot": TwoHotLoss(centers), "expectation": ExpectationLoss(centers)},
        weights={"two_hot": 1.0, "expectation": 0.5},
    )
    task.set_loss(composite)

    logits = torch.randn(2, 57, requires_grad=True)
    target = torch.tensor([[-90.0, 0.0, 90.0], [-45.0, 15.0, 45.0]])
    result = task.compute(
        ModelOutput(outputs={"pose": logits}), Batch(inputs={}, targets={"pose": target}), Stage.TRAIN
    )
    assert torch.isfinite(result.loss)
    assert set(result.metrics) == {"loss_two_hot", "loss_expectation"}
    result.loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()

    assert task.predict(logits.detach()).shape == (2, 3)
    reg_pair = task.metric_inputs(
        ModelOutput(outputs={"pose": logits.detach()}),
        Batch(inputs={}, targets={"pose": target}),
        Stage.VAL,
    )
    assert reg_pair is not None and reg_pair[0].shape == (2, 3) and reg_pair[1].shape == (2, 3)

    bins_pair = task.metric_inputs(
        ModelOutput(outputs={"pose": logits.detach()}),
        Batch(inputs={}, targets={"pose": target}),
        Stage.VAL,
        view="bins",
    )
    assert bins_pair is not None
    assert bins_pair[0].shape == (6, 19)
    assert bins_pair[1].tolist() == [0, 9, 18, 4, 10, 13]
    assert task.state_dict() == {}


@pytest.mark.parametrize("bad_loss_cls", [nn.MSELoss, nn.L1Loss, nn.SmoothL1Loss, nn.HuberLoss])
def test_binned_regression_rejects_raw_scalar_regression_losses(bad_loss_cls: type[nn.Module]) -> None:
    info = TargetInfo(name="age", num_outputs=1, value_range=(0.0, 100.0))
    with pytest.raises(ConfigError, match="expectation"):
        BinnedRegressionTask(name="age", target_info=info, num_bins=5, loss=bad_loss_cls())

    task = BinnedRegressionTask(name="age", target_info=info, num_bins=5)
    composite = CompositeLoss(
        losses={"hl_gauss": HLGaussLoss(task.loss_context(info)["bin_centers"]), "bad": bad_loss_cls()},
    )
    with pytest.raises(ConfigError, match="expectation"):
        task.set_loss(composite)


def test_binned_regression_accepts_custom_loss_and_rejects_invalid_configs() -> None:
    info = TargetInfo(name="age", num_outputs=1, value_range=(0.0, 100.0))

    class _CustomBinnedLoss(nn.Module):
        def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
            return (logits.mean(dim=1) - target).abs().mean()

    task = BinnedRegressionTask(name="age", target_info=info, num_bins=5, loss=_CustomBinnedLoss())
    out = task.compute(
        ModelOutput(outputs={"age": torch.zeros(2, 5)}),
        Batch(inputs={}, targets={"age": torch.tensor([10.0, 20.0])}),
        Stage.TRAIN,
    )
    assert out.loss.item() == pytest.approx(15.0)

    with pytest.raises(ConfigError, match="value_range"):
        BinnedRegressionTask(name="age", target_info=TargetInfo(name="age", num_outputs=1), num_bins=5)
    with pytest.raises(ConfigError, match="without classes"):
        BinnedRegressionTask(name="age", target_info=TargetInfo(name="age", classes=("a", "b")), num_bins=5)
    with pytest.raises(ConfigError, match="num_bins"):
        BinnedRegressionTask(name="age", target_info=info, num_bins=1)
    with pytest.raises(ConfigError, match="num_bins"):
        BinnedRegressionTask(name="age", target_info=info, num_bins=True)
    with pytest.raises(ConfigError, match="metric view"):
        task.metric_context(info, view="unknown")
    with pytest.raises(ConfigError, match="metric view"):
        task.metric_inputs(
            ModelOutput(outputs={"age": torch.zeros(2, 5)}),
            Batch(inputs={}, targets={"age": torch.tensor([10.0, 20.0])}),
            Stage.VAL,
            view="unknown",
        )

    # Rejects mismatched bin_centers on built-in binned losses (directly and inside CompositeLoss).
    mismatch_task = BinnedRegressionTask(name="age", target_info=info, num_bins=3)
    with pytest.raises(ConfigError, match="do not match task bin_centers"):
        mismatch_task.set_loss(TwoHotLoss([0.0, 1.0, 2.0]))
    with pytest.raises(ConfigError, match=r"loss\.bad.*do not match task bin_centers"):
        mismatch_task.set_loss(
            CompositeLoss(losses={"hl": HLGaussLoss(mismatch_task.bin_centers), "bad": TwoHotLoss([0.0, 1.0, 2.0])}),
        )

    # Rejects non-scalar loss outputs (including batch_size=1 and CompositeLoss).
    non_scalar = ExpectationLoss(mismatch_task.bin_centers, distance=nn.MSELoss(reduction="none"))
    mismatch_task.set_loss(non_scalar)
    with pytest.raises(ModelError, match=r"scalar \(0D\)"):
        mismatch_task.compute(
            ModelOutput(outputs={"age": torch.zeros(1, 3)}),
            Batch(inputs={}, targets={"age": torch.tensor([10.0])}),
            Stage.TRAIN,
        )
    mismatch_task.set_loss(
        CompositeLoss(losses={"hl": HLGaussLoss(mismatch_task.bin_centers), "bad": non_scalar}),
    )
    with pytest.raises(ModelError, match=r"term 'bad'.*scalar \(0D\)"):
        mismatch_task.compute(
            ModelOutput(outputs={"age": torch.zeros(2, 3)}),
            Batch(inputs={}, targets={"age": torch.tensor([10.0, 20.0])}),
            Stage.TRAIN,
        )

    bad_logits: Any = torch.zeros(2, 4)
    with pytest.raises(ModelError):
        task.predict(bad_logits)
