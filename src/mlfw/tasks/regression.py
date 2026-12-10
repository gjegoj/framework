"""Continuous and binned scalar/multi-output regression tasks."""

from __future__ import annotations

from typing import Any, ClassVar

import torch
from torch import Tensor, nn

from mlfw.core import Batch, ConfigError, Geometry, Layout, ModelError, ModelOutput, Stage, TargetInfo, TensorInfo
from mlfw.losses import HLGaussLoss, as_bin_centers, expected_bin_value, iter_loss_terms
from mlfw.tasks.base import Task, TaskResult
from mlfw.tasks.registry import task_registry

_RAW_SCALAR_REGRESSION_LOSSES = (nn.MSELoss, nn.L1Loss, nn.SmoothL1Loss, nn.HuberLoss)


def _require_continuous_target(target: TargetInfo, *, context: str) -> int:
    if target.geometry is not Geometry.NONE:
        raise ConfigError(f"{context} requires a global target.")
    if target.classes is not None:
        raise ConfigError(
            f"{context} expects continuous targets without classes; use ContinuousEncoder instead.",
        )
    if target.num_outputs is None or target.num_outputs < 1:
        raise ConfigError(f"{context} requires TargetInfo.num_outputs >= 1.")
    return target.num_outputs


@task_registry.register("regression")
class RegressionTask(Task):
    """Continuous regression supervising scalar (1-output) or multi-output global predictions.

    Args:
        name (str): Task name injected from config.
        target_info (TargetInfo): Target metadata from ``ContinuousEncoder``.
        weight (float): Multi-task loss weight. Defaults to ``1.0``.
        loss (nn.Module | None): Optional custom loss; defaults to ``MSELoss``.
    """

    def __init__(
        self,
        name: str,
        target_info: TargetInfo,
        weight: float = 1.0,
        loss: nn.Module | None = None,
    ) -> None:
        super().__init__(name=name, weight=weight)
        self.num_outputs = self.prediction_info(target_info).channels
        self.set_loss(loss if loss is not None else nn.MSELoss())

    def prediction_info(self, target: TargetInfo) -> TensorInfo:
        """Require a global continuous target (no class vocabulary) with ``num_outputs >= 1``."""
        num_outputs = _require_continuous_target(target, context=f"RegressionTask '{self.name}'")
        return TensorInfo(Layout.GLOBAL, num_outputs)

    def metric_context(self, target: TargetInfo, *, view: str | None = None) -> dict[str, Any]:
        """Provide ``num_outputs`` to regression TorchMetrics that accept it."""
        self.validate_metric_view(view)
        return {"num_outputs": target.num_outputs}

    def _align_shapes(self, predictions: Tensor, target: Tensor) -> tuple[Tensor, Tensor]:
        if predictions.ndim != 2 or predictions.shape[1] != self.num_outputs:
            raise ModelError(
                f"RegressionTask '{self.name}' requires predictions (B, {self.num_outputs}), "
                f"got {tuple(predictions.shape)}.",
            )
        # Align scalar (B, 1) predictions with 1D (B,) targets to avoid silent (B, 1) - (B,) -> (B, B) broadcasting.
        if target.ndim == 1 and self.num_outputs == 1 and target.shape[0] == predictions.shape[0]:
            return predictions.squeeze(1), target.to(dtype=predictions.dtype)
        if target.shape == predictions.shape:
            return predictions, target.to(dtype=predictions.dtype)
        raise ModelError(
            f"RegressionTask '{self.name}' target shape {tuple(target.shape)} does not match "
            f"predictions shape {tuple(predictions.shape)}.",
        )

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
        return self._align_shapes(model_output.outputs[self.name], batch.targets[self.name])

    def compute(self, model_output: ModelOutput, batch: Batch, stage: Stage) -> TaskResult:
        """Compute unweighted regression loss over shape-aligned predictions and targets."""
        predictions, target = self._align_shapes(model_output.outputs[self.name], batch.targets[self.name])
        return self._evaluate_loss(predictions, target)

    def predict(self, logits: Tensor) -> Tensor:
        """Return raw continuous predictions ``(B, num_outputs)`` unchanged."""
        return logits


@task_registry.register("binned_regression")
class BinnedRegressionTask(Task):
    """Continuous regression trained via ordered bin logits and decoded by expectation.

    Owns the uniform ``bin_centers`` grid over ``target_info.value_range`` and exposes both
    regression metrics (default ``view=None``, comparing expected values against exact ``y``)
    and bin-classification metrics (``view='bins'``, comparing bin logits against nearest bin).

    Args:
        name (str): Task name injected from config.
        target_info (TargetInfo): Target metadata from ``ContinuousEncoder`` with ``value_range``.
        num_bins (int): Number of ordered bins per output component (``>= 2``).
        weight (float): Multi-task loss weight. Defaults to ``1.0``.
        loss (nn.Module | None): Optional custom loss; defaults to ``HLGaussLoss``.
    """

    metric_views: ClassVar[tuple[str, ...]] = ("bins",)
    bin_centers: Tensor

    def __init__(
        self,
        name: str,
        target_info: TargetInfo,
        num_bins: int,
        weight: float = 1.0,
        loss: nn.Module | None = None,
    ) -> None:
        super().__init__(name=name, weight=weight)
        if type(num_bins) is not int or num_bins < 2:
            raise ConfigError(f"BinnedRegressionTask '{name}': num_bins must be an int >= 2, got {num_bins!r}.")
        self.num_bins = num_bins
        self.prediction_info(target_info)
        self.num_outputs = _require_continuous_target(target_info, context=f"BinnedRegressionTask '{name}'")
        assert target_info.value_range is not None

        low, high = target_info.value_range
        centers = as_bin_centers(
            torch.linspace(low, high, num_bins, dtype=torch.float64),
            context=f"BinnedRegressionTask '{name}'",
        )
        self.register_buffer("bin_centers", centers, persistent=False)
        self.set_loss(loss if loss is not None else HLGaussLoss(self.bin_centers))

    def _validate_loss(self, loss: nn.Module) -> None:
        super()._validate_loss(loss)
        expected_centers = self.bin_centers.detach().cpu()
        for path, term in iter_loss_terms(loss):
            location = f" (term '{path}')" if path != "loss" else ""
            if isinstance(term, _RAW_SCALAR_REGRESSION_LOSSES):
                raise ConfigError(
                    f"BinnedRegressionTask '{self.name}'{location} does not accept raw {type(term).__name__} "
                    "directly over bin logits; wrap it with ExpectationLoss "
                    "(e.g., {_target_: expectation, distance: {_target_: mse}}).",
                )
            term_centers = getattr(term, "bin_centers", None)
            if isinstance(term_centers, Tensor):
                actual_centers = term_centers.detach().to(device="cpu", dtype=torch.float32)
                if actual_centers.shape != expected_centers.shape or not torch.equal(actual_centers, expected_centers):
                    raise ConfigError(
                        f"BinnedRegressionTask '{self.name}'{location}: {type(term).__name__} bin_centers "
                        f"{actual_centers.tolist()} do not match task bin_centers {expected_centers.tolist()}.",
                    )

    def prediction_info(self, target: TargetInfo) -> TensorInfo:
        """Require a global continuous target with ``value_range`` and emit ``num_outputs * num_bins`` channels."""
        num_outputs = _require_continuous_target(target, context=f"BinnedRegressionTask '{self.name}'")
        if target.value_range is None:
            raise ConfigError(
                f"BinnedRegressionTask '{self.name}' requires TargetInfo.value_range; "
                "set value_range: [low, high] on ContinuousEncoder.",
            )
        return TensorInfo(Layout.GLOBAL, num_outputs * self.num_bins)

    def loss_context(self, target: TargetInfo) -> dict[str, Any]:
        """Inject ``bin_centers`` derived from ``value_range`` and ``num_bins`` into binned losses."""
        return {**super().loss_context(target), "bin_centers": self.bin_centers.tolist()}

    def metric_context(self, target: TargetInfo, *, view: str | None = None) -> dict[str, Any]:
        """Provide ``num_outputs`` for default regression metrics or ``num_classes`` for ``view='bins'``."""
        self.validate_metric_view(view)
        if view == "bins":
            # Local translation into TorchMetrics' dialect; TargetInfo.classes remains None.
            return {"num_classes": self.num_bins}
        return {"num_outputs": target.num_outputs}

    def _reshape_logits(self, logits: Tensor) -> Tensor:
        expected_channels = self.num_outputs * self.num_bins
        if logits.ndim != 2 or logits.shape[1] != expected_channels:
            raise ModelError(
                f"BinnedRegressionTask '{self.name}' requires logits (B, {expected_channels}), "
                f"got {tuple(logits.shape)}.",
            )
        return logits.reshape(logits.shape[0], self.num_outputs, self.num_bins)

    def _align_targets(self, target: Tensor, *, batch_size: int) -> Tensor:
        if target.ndim == 1 and self.num_outputs == 1 and target.shape[0] == batch_size:
            return target.to(dtype=torch.float32).unsqueeze(1)
        if target.ndim == 2 and target.shape == (batch_size, self.num_outputs):
            return target.to(dtype=torch.float32)
        raise ModelError(
            f"BinnedRegressionTask '{self.name}' target shape {tuple(target.shape)} does not match "
            f"expected shape ({batch_size}, {self.num_outputs}).",
        )

    def _prepare_batch(self, model_output: ModelOutput, batch: Batch) -> tuple[Tensor, Tensor]:
        logits = model_output.outputs[self.name]
        reshaped = self._reshape_logits(logits)
        targets = self._align_targets(batch.targets[self.name], batch_size=logits.shape[0])
        return reshaped, targets

    def compute(self, model_output: ModelOutput, batch: Batch, stage: Stage) -> TaskResult:
        """Compute unweighted binned regression loss over flattened ``(B * D, K)`` logits and exact targets."""
        reshaped, targets = self._prepare_batch(model_output, batch)
        return self._evaluate_loss(reshaped.reshape(-1, self.num_bins), targets.reshape(-1))

    def predict(self, logits: Tensor) -> Tensor:
        """Decode bin logits ``(B, D * K)`` into FP32 expected continuous values ``(B, D)``."""
        return expected_bin_value(self._reshape_logits(logits), self.bin_centers)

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
        reshaped, targets = self._prepare_batch(model_output, batch)

        if view == "bins":
            logits_flat = reshaped.reshape(-1, self.num_bins)
            values_flat = targets.reshape(-1)
            centers = self.bin_centers.to(device=values_flat.device, dtype=torch.float32)
            nearest_bins = (centers.unsqueeze(0) - values_flat.unsqueeze(1)).abs().argmin(dim=1)
            return logits_flat, nearest_bins

        predicted = expected_bin_value(reshaped, self.bin_centers)
        if self.num_outputs == 1:
            return predicted.squeeze(1), targets.squeeze(1)
        return predicted, targets
