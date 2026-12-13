"""Continuous and binned scalar/multi-output regression tasks."""

from __future__ import annotations

from typing import Any, ClassVar

import torch
from torch import Tensor, nn

from mlfw.core import Batch, ConfigError, Geometry, Layout, ModelError, ModelOutput, Stage, TargetInfo, TensorInfo
from mlfw.losses import BinnedRegressionLoss, HLGaussLoss, as_bin_centers, expected_bin_value, iter_loss_terms
from mlfw.tasks.base import Task, TaskResult
from mlfw.tasks.registry import task_registry


@task_registry.register("regression")
class RegressionTask(Task):
    """Continuous regression supervising scalar (1-output) or multi-output global predictions.

    Args:
        target_info (TargetInfo): Target metadata from ``ContinuousEncoder``.
        weight (float): Nonnegative loss weight. Defaults to ``1.0``.
    """

    def __init__(self, target_info: TargetInfo, *, weight: float = 1.0) -> None:
        super().__init__(target_info, weight=weight)
        self.num_outputs = _require_continuous_target(target_info, context=self.context)

    @property
    def prediction_info(self) -> TensorInfo:
        return TensorInfo(Layout.GLOBAL, self.num_outputs)

    def default_loss(self) -> nn.Module:
        return nn.MSELoss()

    def compute(self, model_output: ModelOutput, batch: Batch, stage: Stage) -> TaskResult:
        """Compute unweighted regression loss over shape-aligned predictions and targets."""
        predictions, target = self._prepare_batch(model_output, batch)
        return self._evaluate_loss(predictions, target)

    def predict(self, output: Tensor) -> Tensor:
        """Return raw continuous predictions ``(B, num_outputs)`` unchanged."""
        return output

    def metric_context(self, *, view: str | None = None) -> dict[str, Any]:
        """Provide ``num_outputs`` to regression TorchMetrics that accept it."""
        self.validate_metric_view(view)
        return {"num_outputs": self.num_outputs}

    def metric_inputs(
        self,
        model_output: ModelOutput,
        batch: Batch,
        stage: Stage,
        *,
        view: str | None = None,
    ) -> tuple[Tensor, Tensor] | None:
        """Return shape-aligned ``(predictions, targets)`` for regression metrics."""
        self.validate_metric_view(view)
        if self.name not in model_output.outputs or self.name not in batch.targets:
            return None
        return self._prepare_batch(model_output, batch)

    def _prepare_batch(self, model_output: ModelOutput, batch: Batch) -> tuple[Tensor, Tensor]:
        predictions = self._require_output(model_output)
        target = self._require_target(batch)
        if predictions.ndim != 2 or predictions.shape[1] != self.num_outputs:
            raise ModelError(
                f"{self.context} requires predictions (B, {self.num_outputs}), got {tuple(predictions.shape)}.",
            )
        values = _align_target(target, predictions, context=self.context)
        if target.ndim == 1:
            return predictions.squeeze(1).float(), values.squeeze(1)
        return predictions.float(), values


@task_registry.register("binned_regression")
class BinnedRegressionTask(Task):
    """Continuous regression trained via ordered bin logits and decoded by expectation.

    Owns the uniform ``bin_centers`` grid over ``target_info.value_range`` and exposes both
    regression metrics (default ``view=None``, comparing expected values against exact ``y``)
    and bin-classification metrics (``view='bins'``, comparing bin logits against nearest bin).

    Args:
        target_info (TargetInfo): Target metadata from ``ContinuousEncoder`` with ``value_range``.
        num_bins (int): Number of ordered bins per output component (``>= 2``).
        weight (float): Nonnegative loss weight. Defaults to ``1.0``.
    """

    metric_views: ClassVar[tuple[str, ...]] = ("bins",)
    bin_centers: Tensor

    def __init__(self, target_info: TargetInfo, num_bins: int, *, weight: float = 1.0) -> None:
        super().__init__(target_info, weight=weight)
        if type(num_bins) is not int or num_bins < 2:
            raise ConfigError(f"{self.context}: num_bins must be an int >= 2, got {num_bins!r}.")
        self.num_bins = num_bins
        self.num_outputs = _require_continuous_target(target_info, context=self.context)
        if target_info.value_range is None:
            raise ConfigError(
                f"{self.context} requires TargetInfo.value_range; set value_range: [low, high] on ContinuousEncoder.",
            )

        low, high = target_info.value_range
        centers = as_bin_centers(
            torch.linspace(low, high, num_bins, dtype=torch.float64),
            context=self.context,
        )
        self.register_buffer("bin_centers", centers, persistent=False)

    @property
    def prediction_info(self) -> TensorInfo:
        return TensorInfo(Layout.GLOBAL, self.num_outputs * self.num_bins)

    def default_loss(self) -> nn.Module:
        return HLGaussLoss(self.bin_centers)

    def loss_context(self) -> dict[str, Any]:
        """Inject ``bin_centers`` derived from ``value_range`` and ``num_bins`` into binned losses."""
        return {**super().loss_context(), "bin_centers": self.bin_centers.tolist()}

    def compute(self, model_output: ModelOutput, batch: Batch, stage: Stage) -> TaskResult:
        """Preserve each sample's (D, K) logits and D continuous targets for the loss."""
        bin_logits, target = self._prepare_batch(model_output, batch)
        return self._evaluate_loss(bin_logits, target)

    def predict(self, output: Tensor) -> Tensor:
        """Decode bin logits ``(B, D * K)`` into FP32 expected continuous values ``(B, D)``."""
        return expected_bin_value(self._reshape_logits(output), self.bin_centers)

    def metric_context(self, *, view: str | None = None) -> dict[str, Any]:
        """Provide ``num_outputs`` for default regression metrics or ``num_classes`` for ``view='bins'``."""
        self.validate_metric_view(view)
        if view == "bins":
            # Local translation into TorchMetrics' dialect; TargetInfo.classes remains None.
            return {"num_classes": self.num_bins}
        return {"num_outputs": self.num_outputs}

    def metric_inputs(
        self,
        model_output: ModelOutput,
        batch: Batch,
        stage: Stage,
        *,
        view: str | None = None,
    ) -> tuple[Tensor, Tensor] | None:
        """Return expected values vs. exact ``y`` (default), or bin logits vs. nearest bin (``view='bins'``)."""
        self.validate_metric_view(view)
        if self.name not in model_output.outputs or self.name not in batch.targets:
            return None
        bin_logits, target = self._prepare_batch(model_output, batch)

        if view == "bins":
            centers = self.bin_centers.to(device=target.device, dtype=torch.float32)
            nearest_bins = (centers - target.reshape(-1, 1)).abs().argmin(dim=1)
            return bin_logits.reshape(-1, self.num_bins), nearest_bins

        predictions = expected_bin_value(bin_logits, self.bin_centers)
        if self.num_outputs == 1:
            return predictions.squeeze(1), target.squeeze(1)
        return predictions, target

    def _validate_loss(self, loss: nn.Module) -> None:
        expected_centers = self.bin_centers.cpu()
        for path, term in iter_loss_terms(loss):
            if not isinstance(term, BinnedRegressionLoss):
                raise ConfigError(
                    f"{self.context} requires BinnedRegressionLoss at {path}, "
                    f"got {type(term).__name__}. For continuous predictions use "
                    "{_target_: expectation, distance: {_target_: mse}}.",
                )
            actual_centers = term.bin_centers.cpu()
            if not torch.equal(actual_centers, expected_centers):
                raise ConfigError(
                    f"{self.context} at {path}: {type(term).__name__} bin_centers "
                    f"{actual_centers.tolist()} do not match task bin_centers {expected_centers.tolist()}.",
                )

    def _prepare_batch(self, model_output: ModelOutput, batch: Batch) -> tuple[Tensor, Tensor]:
        bin_logits = self._reshape_logits(self._require_output(model_output))
        target = _align_target(self._require_target(batch), bin_logits, context=self.context)
        return bin_logits, target

    def _reshape_logits(self, logits: Tensor) -> Tensor:
        expected_channels = self.num_outputs * self.num_bins
        if logits.ndim != 2 or logits.shape[1] != expected_channels:
            raise ModelError(
                f"{self.context} requires logits (B, {expected_channels}), got {tuple(logits.shape)}.",
            )
        return logits.reshape(logits.shape[0], self.num_outputs, self.num_bins)


def _align_target(target: Tensor, output: Tensor, *, context: str) -> Tensor:
    """Align scalar and vector targets with the batch and output axes without rounding to the model dtype."""
    expected = output.shape[:2]
    values = target.unsqueeze(1) if target.ndim == 1 else target
    if values.shape != expected:
        raise ModelError(f"{context} target shape {tuple(target.shape)} does not match expected {tuple(expected)}.")
    return values.float()


def _require_continuous_target(target_info: TargetInfo, *, context: str) -> int:
    if target_info.geometry is not Geometry.NONE:
        raise ConfigError(f"{context} requires a global target.")
    if target_info.classes is not None:
        raise ConfigError(
            f"{context} expects continuous targets without classes; use ContinuousEncoder instead.",
        )
    if target_info.num_outputs is None or target_info.num_outputs < 1:
        raise ConfigError(f"{context} requires a target_encoder with num_outputs >= 1.")
    return target_info.num_outputs
