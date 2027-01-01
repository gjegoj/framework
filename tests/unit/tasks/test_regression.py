"""Regression tasks with continuous predictions or ordered bin logits."""

import math

import pytest
import torch
from torch import nn
from torchmetrics.classification import MulticlassAccuracy
from torchmetrics.regression import MeanAbsoluteError, R2Score

from mlfw.core import (
    CATALOG,
    Batch,
    ConfigError,
    DataError,
    Geometry,
    Layout,
    ModelError,
    ModelOutput,
    Stage,
    TargetInfo,
    TensorInfo,
)
from mlfw.losses import BinnedRegressionLoss, CompositeLoss, ExpectationLoss, HLGaussLoss, TwoHotLoss
from mlfw.tasks import BinnedRegressionTask, RegressionTask, Task, TaskResult


def test_project_task_reuses_loss_reporting_and_metric_guards() -> None:
    class VectorTask(Task):
        @property
        def output_info(self) -> TensorInfo:
            return TensorInfo(Layout.GLOBAL, 2)

        def compute_loss(self, model_output: ModelOutput, batch: Batch, stage: Stage) -> TaskResult:
            return self.apply_loss(self._require_output(model_output, batch), self._require_target(batch))

        def predict(self, output: torch.Tensor) -> torch.Tensor:
            return output.abs()

        def _metric_kwargs(self, *, view: str | None) -> dict[str, int]:
            return {"num_outputs": 2}

    task = VectorTask(TargetInfo("distance", num_outputs=2), weight=0.25)
    task.set_loss(CompositeLoss({"absolute": nn.L1Loss(), "squared": nn.MSELoss()}, {"absolute": 0.5}))
    output = ModelOutput({"distance": torch.tensor([[-1.0, 3.0]])})
    batch = Batch({}, size=1, targets={"distance": torch.tensor([[1.0, 3.0]])})
    result = task.compute_loss(output, batch, Stage.TRAIN)
    assert result.loss.item() == 2.5
    assert result.logs == {"loss_absolute": 1.0, "loss_squared": 2.0}
    pair = task.metric_inputs(output, batch, Stage.VAL)
    assert pair is not None
    torch.testing.assert_close(MeanAbsoluteError(**task.metric_kwargs())(pair.preds, pair.target), torch.zeros(2))
    assert task.metric_inputs(ModelOutput({}), batch, Stage.VAL) is None
    assert task.metric_inputs(output, Batch({}, size=1), Stage.VAL) is None
    with pytest.raises(ConfigError, match=r"distance.*view"):
        task.metric_kwargs(view="bins")
    with pytest.raises(ConfigError, match=r"distance.*view"):
        task.metric_inputs(output, batch, Stage.VAL, view="bins")


@pytest.mark.parametrize("shape", [(2,), (2, 1)])
def test_project_scalar_regression_aligns_targets_before_computing_loss(shape: tuple[int, ...]) -> None:
    class DistanceTask(RegressionTask):
        def predict(self, output: torch.Tensor) -> torch.Tensor:
            return output.abs()

    task = DistanceTask(TargetInfo("distance", num_outputs=1))
    task.set_loss()
    scores = torch.tensor([[1.0], [3.0]], requires_grad=True)
    output = ModelOutput({"distance": scores})
    batch = Batch({}, size=2, targets={"distance": torch.tensor([1.0, 3.0]).reshape(shape)})
    loss = task.compute_loss(output, batch, Stage.TRAIN).loss
    assert loss.item() == 0.0
    loss.backward()
    torch.testing.assert_close(scores.grad, torch.zeros_like(scores))
    pair = task.metric_inputs(ModelOutput({"distance": -scores}), batch, Stage.VAL)
    assert pair is not None
    assert MeanAbsoluteError()(pair.preds, pair.target).item() == 0.0


@pytest.mark.parametrize("inputs", [(torch.ones(2),), (torch.ones(2), None), (torch.ones(2),) * 3])
def test_composite_loss_requires_output_and_target_tensors(inputs: tuple[torch.Tensor | None, ...]) -> None:
    task = RegressionTask(TargetInfo("age", num_outputs=1))
    task.set_loss(CompositeLoss({"mse": nn.MSELoss()}))
    with pytest.raises(ConfigError, match=r"age.*CompositeLoss.*two tensors"):
        task.apply_loss(*inputs)


def test_regression_metrics_decode_predictions_before_aligning_scalar_targets() -> None:
    class LogAgeTask(RegressionTask):
        def compute_loss(self, model_output: ModelOutput, batch: Batch, stage: Stage) -> TaskResult:
            output, age = self._prepare_batch(model_output, batch)
            return self.apply_loss(output, age.log1p())

        def predict(self, output: torch.Tensor) -> torch.Tensor:
            assert output.shape == (2, 1)
            return output.expm1()

    task = LogAgeTask(TargetInfo("age", num_outputs=1))
    task.set_loss()
    output = ModelOutput({"age": torch.tensor([[2.0], [4.0]]).log()})
    batch = Batch({}, size=2, targets={"age": torch.tensor([1.0, 3.0])})
    assert task.compute_loss(output, batch, Stage.TRAIN).loss.item() == 0.0
    pair = task.metric_inputs(output, batch, Stage.VAL)
    assert pair is not None
    torch.testing.assert_close(pair.preds, torch.tensor([1.0, 3.0]))
    assert MeanAbsoluteError()(pair.preds, pair.target).item() == 0.0


def test_binned_metrics_use_the_project_decoder_only_for_continuous_predictions() -> None:
    class ModeTask(BinnedRegressionTask):
        def predict(self, output: torch.Tensor) -> torch.Tensor:
            return self.bin_centers[output.argmax(dim=1, keepdim=True)]

    task = ModeTask(TargetInfo("age", num_outputs=1, value_range=(0, 20)), num_bins=3)
    probabilities = torch.tensor([[0.6, 0.2, 0.2], [0.2, 0.2, 0.6]])
    output = ModelOutput({"age": probabilities.log()})
    batch = Batch({}, size=2, targets={"age": torch.tensor([0.0, 20.0])})
    pair = task.metric_inputs(output, batch, Stage.VAL)
    assert pair is not None
    torch.testing.assert_close(pair.preds, torch.tensor([0.0, 20.0]))
    bins = task.metric_inputs(output, batch, Stage.VAL, view="bins")
    assert bins is not None
    torch.testing.assert_close(bins.preds, probabilities)
    torch.testing.assert_close(bins.target, torch.tensor([0, 2]))
    with pytest.raises(ModelError, match=r"age.*logits.*3.*2, 2"):
        task.metric_inputs(ModelOutput({"age": torch.ones(2, 2)}), batch, Stage.VAL)


def test_regression_can_predict_before_loss_setup_but_compute_requires_a_loss() -> None:
    task = RegressionTask(TargetInfo("age", num_outputs=1))
    predictions = torch.tensor([[2.0]])
    batch = Batch(inputs={}, size=1, targets={"age": torch.tensor([5.0])})
    output = ModelOutput(outputs={"age": predictions})
    with pytest.raises(ConfigError, match=r"age.*set_loss"):
        task.compute_loss(output, batch, Stage.TRAIN)
    torch.testing.assert_close(task.predict(output=predictions), predictions)
    task.set_loss(nn.L1Loss())
    assert task.compute_loss(output, batch, Stage.TRAIN).loss.item() == 3.0
    task.set_loss()
    assert task.compute_loss(output, batch, Stage.TRAIN).loss.item() == 9.0


def test_regression_task_scalar_aligns_1d_and_2d_targets_without_broadcasting_bug() -> None:
    info = TargetInfo(name="age", num_outputs=1)
    task = RegressionTask(info)
    task.set_loss()

    assert CATALOG.registry("tasks").get("regression") is RegressionTask
    assert task.output_info == TensorInfo(layout=Layout.GLOBAL, channels=1)
    assert task.metric_kwargs() == {"num_outputs": 1}

    preds = torch.tensor([[1.0], [3.0], [5.0]], requires_grad=True)
    targets_1d = torch.tensor([1.0, 2.0, 5.0])
    # Exact MSE is ((0)^2 + (1)^2 + (0)^2) / 3 = 1/3 (silent (3,1)-(3,) broadcasting would give much larger value).
    res = task.compute_loss(
        ModelOutput(outputs={"age": preds}), Batch(inputs={}, size=3, targets={"age": targets_1d}), Stage.TRAIN
    )
    assert torch.isclose(res.loss, torch.tensor(1.0 / 3.0))
    res.loss.backward()

    # 2D (B, 1) target also works directly.
    res_2d = task.compute_loss(
        ModelOutput(outputs={"age": preds.detach()}),
        Batch(inputs={}, size=3, targets={"age": targets_1d.unsqueeze(1)}),
        Stage.VAL,
    )
    assert torch.isclose(res_2d.loss, torch.tensor(1.0 / 3.0))

    # Real TorchMetrics MAE and R2Score work with metric_kwargs + metric_inputs.
    mae = MeanAbsoluteError(**task.metric_kwargs())
    r2 = R2Score()
    pair = task.metric_inputs(
        ModelOutput(outputs={"age": preds.detach()}), Batch(inputs={}, size=3, targets={"age": targets_1d}), Stage.VAL
    )
    assert pair is not None
    mae.update(pair.preds, pair.target)
    r2.update(pair.preds, pair.target)
    assert mae.compute().item() == pytest.approx(1.0 / 3.0, abs=1e-5)
    assert torch.isfinite(r2.compute())

    # predict() keeps stable (B, D) output shape.
    assert task.predict(preds).shape == (3, 1)


@pytest.mark.parametrize(("dtype", "offset"), [(torch.bfloat16, 0.125), (torch.float16, 0.015625)])
def test_regression_preserves_target_precision_for_loss_gradient_and_metrics(dtype: torch.dtype, offset: float) -> None:
    task = RegressionTask(TargetInfo("age", num_outputs=1))
    task.set_loss()
    predictions = torch.tensor([[100.0]], dtype=dtype, requires_grad=True)
    output = ModelOutput(outputs={"age": predictions})
    batch = Batch(inputs={}, size=1, targets={"age": torch.tensor([100.0 + offset])})

    with torch.autocast("cpu", dtype=dtype):
        result = task.compute_loss(output, batch, Stage.TRAIN)
        pair = task.metric_inputs(output, batch, Stage.TRAIN)

    torch.testing.assert_close(result.loss, torch.tensor(offset**2), rtol=0, atol=0)
    result.loss.backward()
    torch.testing.assert_close(predictions.grad, torch.tensor([[-2 * offset]], dtype=dtype), rtol=0, atol=0)
    assert pair is not None
    torch.testing.assert_close(MeanAbsoluteError()(pair.preds, pair.target), torch.tensor(offset), rtol=0, atol=0)


def test_regression_task_multi_output_and_validation() -> None:
    info = TargetInfo(name="coords", num_outputs=3)
    task = RegressionTask(info)
    task.set_loss(nn.L1Loss())

    assert task.output_info == TensorInfo(layout=Layout.GLOBAL, channels=3)
    preds = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    targets = torch.tensor([[1.0, 3.0, 3.0], [2.0, 5.0, 6.0]])
    res = task.compute_loss(
        ModelOutput(outputs={"coords": preds}), Batch(inputs={}, size=2, targets={"coords": targets}), Stage.VAL
    )
    assert torch.isclose(res.loss, nn.L1Loss()(preds, targets))

    mae = MeanAbsoluteError(**task.metric_kwargs())
    pair = task.metric_inputs(
        ModelOutput(outputs={"coords": preds}), Batch(inputs={}, size=2, targets={"coords": targets}), Stage.VAL
    )
    assert pair is not None
    mae.update(pair.preds, pair.target)
    assert mae.compute().shape == (3,)

    with pytest.raises(ConfigError, match="without classes"):
        RegressionTask(TargetInfo(name="bad", classes=("a", "b"), num_outputs=2))
    with pytest.raises(ConfigError, match="num_outputs"):
        RegressionTask(TargetInfo(name="bad"))
    with pytest.raises(ConfigError, match="global"):
        RegressionTask(TargetInfo(name="bad", geometry=Geometry.MASK, num_outputs=1))
    with pytest.raises(DataError, match="target shape"):
        task.compute_loss(
            ModelOutput(outputs={"coords": preds}),
            Batch(inputs={}, size=2, targets={"coords": torch.zeros(2)}),
            Stage.TRAIN,
        )
    with pytest.raises(ConfigError, match="no named metric views"):
        task.metric_kwargs(view="bins")
    with pytest.raises(ConfigError, match="no named metric views"):
        task.metric_inputs(
            ModelOutput(outputs={"coords": preds}),
            Batch(inputs={}, size=2, targets={"coords": targets}),
            Stage.VAL,
            view="bins",
        )


def test_binned_regression_checks_batch_size_and_continuous_target_before_reshaping() -> None:
    task = BinnedRegressionTask(TargetInfo("age", num_outputs=1, value_range=(0, 20)), num_bins=3)
    task.set_loss()
    output = ModelOutput({"age": torch.zeros(2, 3)})
    for evaluate in (task.compute_loss, task.metric_inputs):
        with pytest.raises(ModelError, match=r"age.*batch size 3"):
            evaluate(output, Batch({}, size=3, targets={"age": torch.ones(2)}), Stage.VAL)
        with pytest.raises(DataError, match=r"age.*target.*bool"):
            evaluate(output, Batch({}, size=2, targets={"age": torch.ones(2, dtype=torch.bool)}), Stage.VAL)


def test_binned_regression_acceptance_pins_hl_gauss_predict_expectation_mae_and_bins_view() -> None:
    info = TargetInfo(name="age", num_outputs=1, value_range=(0.0, 100.0))
    task = BinnedRegressionTask(info, num_bins=21)
    task.set_loss()

    assert CATALOG.registry("tasks").get("binned_regression") is BinnedRegressionTask
    assert task.metric_views == ("bins",)
    assert task.output_info == TensorInfo(layout=Layout.GLOBAL, channels=21)
    assert isinstance(task.loss, HLGaussLoss)
    assert task.metric_kwargs() == {"num_outputs": 1}
    assert task.metric_kwargs(view="bins") == {"num_classes": 21}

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
    exp_loss = ExpectationLoss(bin_centers=task.loss_kwargs()["bin_centers"], distance=nn.L1Loss())
    assert exp_loss(logits, target).item() == pytest.approx(1.84395, abs=1e-3)

    # 3. Default regression MAE compares against exact y = 0.0 -> ~1.84395.
    model_output = ModelOutput(outputs={"age": logits})
    batch = Batch(inputs={}, size=1, targets={"age": target})
    mae = MeanAbsoluteError(**task.metric_kwargs())
    reg_pair = task.metric_inputs(model_output, batch, Stage.VAL)
    assert reg_pair is not None
    mae.update(reg_pair.preds, reg_pair.target)
    assert mae.compute().item() == pytest.approx(1.84395, abs=1e-3)

    # 4. view="bins" yields nearest bin index 0 and works with MulticlassAccuracy.
    bins_pair = task.metric_inputs(model_output, batch, Stage.VAL, view="bins")
    assert bins_pair is not None
    torch.testing.assert_close(bins_pair.preds, q_hl.unsqueeze(0))
    assert bins_pair.target.tolist() == [0]
    acc = MulticlassAccuracy(average="micro", **task.metric_kwargs(view="bins"))
    acc.update(bins_pair.preds, bins_pair.target)
    assert acc.compute().item() == pytest.approx(1.0)


def test_binned_regression_preserves_each_point_for_vector_distances() -> None:
    class MeanEuclideanDistance(nn.Module):
        def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
            distances: torch.Tensor = torch.linalg.vector_norm(prediction - target, dim=-1)
            return distances.mean()

    task = BinnedRegressionTask(TargetInfo("xy", num_outputs=2, value_range=(0, 10)), num_bins=3)
    task.set_loss(ExpectationLoss(task.bin_centers, distance=MeanEuclideanDistance()))
    logits = torch.zeros(2, 6, requires_grad=True)
    batch = Batch(inputs={}, size=2, targets={"xy": torch.tensor([[2.0, 1.0], [5.0, 5.0]])})
    result = task.compute_loss(ModelOutput(outputs={"xy": logits}), batch, Stage.TRAIN)

    # Both points decode to (5, 5). Their distances are 5 and 0.
    torch.testing.assert_close(result.loss, torch.tensor(2.5))
    result.loss.backward()
    torch.testing.assert_close(logits.grad, torch.tensor([[-0.5, 0, 0.5, -2 / 3, 0, 2 / 3], [0.0] * 6]))


def test_binned_regression_multi_output_and_composite_loss() -> None:
    info = TargetInfo(name="pose", num_outputs=3, value_range=(-90.0, 90.0))
    task = BinnedRegressionTask(info, num_bins=19)
    centers = task.loss_kwargs()["bin_centers"]
    assert task.output_info == TensorInfo(layout=Layout.GLOBAL, channels=57)

    composite = CompositeLoss(
        losses={"two_hot": TwoHotLoss(centers), "expectation": ExpectationLoss(centers)},
        weights={"two_hot": 1.0, "expectation": 0.5},
    )
    task.set_loss(composite)

    logits = torch.randn(2, 57, requires_grad=True)
    target = torch.tensor([[-90.0, 0.0, 90.0], [-45.0, 15.0, 45.0]])
    result = task.compute_loss(
        ModelOutput(outputs={"pose": logits}), Batch(inputs={}, size=2, targets={"pose": target}), Stage.TRAIN
    )
    assert torch.isfinite(result.loss)
    assert set(result.logs) == {"loss_two_hot", "loss_expectation"}
    result.loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()

    assert task.predict(logits.detach()).shape == (2, 3)
    reg_pair = task.metric_inputs(
        ModelOutput(outputs={"pose": logits.detach()}),
        Batch(inputs={}, size=2, targets={"pose": target}),
        Stage.VAL,
    )
    assert reg_pair is not None and reg_pair.preds.shape == (2, 3) and reg_pair.target.shape == (2, 3)

    bins_pair = task.metric_inputs(
        ModelOutput(outputs={"pose": logits.detach()}),
        Batch(inputs={}, size=2, targets={"pose": target}),
        Stage.VAL,
        view="bins",
    )
    assert bins_pair is not None
    assert bins_pair.preds.shape == (6, 19)
    assert bins_pair.target.tolist() == [0, 9, 18, 4, 10, 13]
    assert bins_pair.row_indices is not None and bins_pair.row_indices.tolist() == [0, 0, 0, 1, 1, 1]
    assert task.state_dict() == {}


class CustomMSE(nn.Module):
    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return (prediction - target).square().mean()


@pytest.mark.parametrize("bad_loss_cls", [nn.MSELoss, nn.L1Loss, nn.SmoothL1Loss, nn.HuberLoss, CustomMSE])
def test_binned_regression_rejects_raw_scalar_regression_losses(bad_loss_cls: type[nn.Module]) -> None:
    info = TargetInfo(name="age", num_outputs=1, value_range=(0.0, 100.0))
    with pytest.raises(ConfigError, match="expectation"):
        BinnedRegressionTask(info, num_bins=5).set_loss(bad_loss_cls())

    task = BinnedRegressionTask(info, num_bins=5)
    composite = CompositeLoss(
        losses={"hl_gauss": HLGaussLoss(task.loss_kwargs()["bin_centers"]), "bad": bad_loss_cls()},
    )
    with pytest.raises(ConfigError, match=r"loss\.losses\.bad.*expectation"):
        task.set_loss(composite)


def test_regression_rejects_binned_loss_on_continuous_predictions() -> None:
    task = RegressionTask(TargetInfo("age", num_outputs=1))
    with pytest.raises(ConfigError, match=r"RegressionTask 'age'.*loss\.losses\.bins"):
        task.set_loss(CompositeLoss({"value": nn.MSELoss(), "bins": TwoHotLoss([0, 1, 2])}))


def test_binned_regression_accepts_custom_loss() -> None:
    class CustomBinnedLoss(BinnedRegressionLoss):
        def forward(self, outputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            assert outputs.shape == (2, 1, 5)
            assert targets.shape == (2, 1)
            return (outputs.mean(dim=-1) - targets).abs().mean()

    info = TargetInfo(name="age", num_outputs=1, value_range=(0.0, 100.0))
    task = BinnedRegressionTask(info, num_bins=5)
    task.set_loss(CustomBinnedLoss([0, 25, 50, 75, 100]))
    out = task.compute_loss(
        ModelOutput(outputs={"age": torch.zeros(2, 5)}),
        Batch(inputs={}, size=2, targets={"age": torch.tensor([10.0, 20.0])}),
        Stage.TRAIN,
    )
    assert out.loss.item() == pytest.approx(15.0)


def test_binned_regression_rejects_invalid_configs() -> None:
    info = TargetInfo(name="age", num_outputs=1, value_range=(0.0, 100.0))
    task = BinnedRegressionTask(info, num_bins=5)
    with pytest.raises(ConfigError, match="value_range"):
        BinnedRegressionTask(TargetInfo(name="age", num_outputs=1), num_bins=5)
    with pytest.raises(ConfigError, match="without classes"):
        BinnedRegressionTask(TargetInfo(name="age", classes=("a", "b")), num_bins=5)
    with pytest.raises(ConfigError, match="num_bins"):
        BinnedRegressionTask(info, num_bins=1)
    with pytest.raises(ConfigError, match="num_bins"):
        BinnedRegressionTask(info, num_bins=True)
    with pytest.raises(ConfigError, match="metric view"):
        task.metric_kwargs(view="unknown")
    with pytest.raises(ConfigError, match="metric view"):
        task.metric_inputs(
            ModelOutput(outputs={"age": torch.zeros(2, 5)}),
            Batch(inputs={}, size=2, targets={"age": torch.tensor([10.0, 20.0])}),
            Stage.VAL,
            view="unknown",
        )

    # Rejects mismatched bin_centers on built-in binned losses (directly and inside CompositeLoss).
    mismatch_task = BinnedRegressionTask(info, num_bins=3)
    with pytest.raises(ConfigError, match="do not match task bin_centers"):
        mismatch_task.set_loss(TwoHotLoss([0.0, 1.0, 2.0]))
    with pytest.raises(ConfigError, match=r"loss\.losses\.bad.*do not match task bin_centers"):
        mismatch_task.set_loss(
            CompositeLoss(losses={"hl": HLGaussLoss(mismatch_task.bin_centers), "bad": TwoHotLoss([0.0, 1.0, 2.0])}),
        )

    # Rejects non-scalar loss outputs (including batch_size=1 and CompositeLoss).
    non_scalar = ExpectationLoss(mismatch_task.bin_centers, distance=nn.MSELoss(reduction="none"))
    mismatch_task.set_loss(non_scalar)
    with pytest.raises(ModelError, match=r"scalar \(0D\)"):
        mismatch_task.compute_loss(
            ModelOutput(outputs={"age": torch.zeros(1, 3)}),
            Batch(inputs={}, size=1, targets={"age": torch.tensor([10.0])}),
            Stage.TRAIN,
        )
    mismatch_task.set_loss(
        CompositeLoss(losses={"hl": HLGaussLoss(mismatch_task.bin_centers), "bad": non_scalar}),
    )
    with pytest.raises(ModelError, match=r"term 'bad'.*scalar \(0D\)"):
        mismatch_task.compute_loss(
            ModelOutput(outputs={"age": torch.zeros(2, 3)}),
            Batch(inputs={}, size=2, targets={"age": torch.tensor([10.0, 20.0])}),
            Stage.TRAIN,
        )

    with pytest.raises(ModelError):
        task.predict(torch.zeros(2, 4))
