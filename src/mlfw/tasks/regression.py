"""Continuous and binned scalar/multi-output regression tasks."""

from __future__ import annotations

from typing import Any, ClassVar

import torch
from torch import Tensor, nn

from mlfw.core import (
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
from mlfw.losses import BinnedRegressionLoss, HLGaussLoss, as_bin_centers, expected_bin_value, iter_loss_terms
from mlfw.tasks._export import BinnedExpected, BinnedSoftmax
from mlfw.tasks.base import MetricInputs, Task, TaskExport, TaskResult
from mlfw.tasks.registry import task_registry


@task_registry.register("regression")
class RegressionTask(Task):
    """Continuous regression supervising scalar (1-output) or multi-output global predictions.

    Args:
        target_info (TargetInfo): Target metadata from ``ContinuousEncoder``.
        weight (float): Nonnegative loss weight. Defaults to ``1.0``.
    """

    export_modes: ClassVar[tuple[str, ...]] = ("raw",)
    preview_kind: ClassVar[str | None] = "regression"

    def __init__(self, target_info: TargetInfo, *, weight: float = 1.0) -> None:
        super().__init__(target_info, weight=weight)
        self.num_outputs = _require_continuous_target(target_info, context=self._context)

    @property
    def output_info(self) -> TensorInfo:
        return TensorInfo(Layout.GLOBAL, self.num_outputs)

    def default_loss(self) -> nn.Module:
        return nn.MSELoss()

    def compute_loss(self, model_output: ModelOutput, batch: Batch, stage: Stage) -> TaskResult:
        """Compute unweighted regression loss over shape-aligned predictions and targets."""
        predictions, target = self._prepare_batch(model_output, batch)
        return self.apply_loss(predictions, target)

    def predict(self, output: Tensor) -> Tensor:
        """Return raw continuous predictions ``(B, num_outputs)`` unchanged."""
        return output

    def _resolve_export(self, mode: str) -> TaskExport:
        resolved = super()._resolve_export(mode)
        return TaskExport(mode=resolved.mode, postprocess=resolved.postprocess, metadata={"semantics": "regression"})

    def _metric_kwargs(self, *, view: str | None) -> dict[str, Any]:
        """Provide ``num_outputs`` to regression TorchMetrics that accept it."""
        return {"num_outputs": self.num_outputs}

    def _metric_inputs(
        self, model_output: ModelOutput, batch: Batch, stage: Stage, *, view: str | None
    ) -> MetricInputs | None:
        """Return shape-aligned ``(predictions, targets)`` for regression metrics."""
        return MetricInputs(*self._prepare_batch(model_output, batch, for_metrics=True))

    def _prepare_batch(
        self, model_output: ModelOutput, batch: Batch, *, for_metrics: bool = False
    ) -> tuple[Tensor, Tensor]:
        output = self._require_output(model_output, batch)
        if output.ndim != 2 or output.shape[1] != self.num_outputs:
            raise ModelError(
                f"{self._context} requires predictions (B, {self.num_outputs}), got {tuple(output.shape)}.",
            )
        target = self._require_target(batch)
        values = _align_target(target, (len(batch), self.num_outputs), context=self._context)
        predictions = self.predict(output.float()) if for_metrics else output.float()
        if target.ndim == 1:
            return predictions.squeeze(1), values.squeeze(1)
        return predictions, values


@task_registry.register("binned_regression")
class BinnedRegressionTask(Task):
    """Continuous regression trained via ordered bin logits and decoded by expectation.

    Owns the uniform ``bin_centers`` grid over ``target_info.value_range`` and exposes both
    regression metrics (default ``view=None``, comparing expected values against exact ``y``)
    and bin-classification metrics (``view='bins'``, comparing bin probabilities against the nearest bin).

    Args:
        target_info (TargetInfo): Target metadata from ``ContinuousEncoder`` with ``value_range``.
        num_bins (int): Number of ordered bins per output component (``>= 2``).
        weight (float): Nonnegative loss weight. Defaults to ``1.0``.
    """

    metric_views: ClassVar[tuple[str, ...]] = ("bins",)
    export_modes: ClassVar[tuple[str, ...]] = ("expected", "softmax", "raw")
    preview_kind: ClassVar[str | None] = "regression"
    bin_centers: Tensor

    def __init__(self, target_info: TargetInfo, num_bins: int, *, weight: float = 1.0) -> None:
        super().__init__(target_info, weight=weight)
        if type(num_bins) is not int or num_bins < 2:
            raise ConfigError(f"{self._context}: num_bins must be an int >= 2, got {num_bins!r}.")
        self.num_bins = num_bins
        self.num_outputs = _require_continuous_target(target_info, context=self._context)
        if target_info.value_range is None:
            raise ConfigError(
                f"{self._context} requires TargetInfo.value_range; set value_range: [low, high] on ContinuousEncoder.",
            )

        low, high = target_info.value_range
        centers = as_bin_centers(
            torch.linspace(low, high, num_bins, dtype=torch.float64),
            context=self._context,
        )
        self.register_buffer("bin_centers", centers, persistent=False)

    @property
    def output_info(self) -> TensorInfo:
        return TensorInfo(Layout.GLOBAL, self.num_outputs * self.num_bins)

    def default_loss(self) -> nn.Module:
        return HLGaussLoss(self.bin_centers)

    def loss_kwargs(self) -> dict[str, Any]:
        """Inject ``bin_centers`` derived from ``value_range`` and ``num_bins`` into binned losses."""
        return {**super().loss_kwargs(), "bin_centers": self.bin_centers.tolist()}

    def compute_loss(self, model_output: ModelOutput, batch: Batch, stage: Stage) -> TaskResult:
        """Preserve each sample's (D, K) logits and D continuous targets for the loss."""
        output, target = self._prepare_batch(model_output, batch)
        return self.apply_loss(output.unflatten(1, (self.num_outputs, self.num_bins)), target)

    def predict(self, output: Tensor) -> Tensor:
        """Decode bin logits ``(B, D * K)`` into FP32 expected continuous values ``(B, D)``."""
        self._validate_logits(output)
        logits = output.unflatten(1, (self.num_outputs, self.num_bins))
        return expected_bin_value(logits, self.bin_centers)

    def _resolve_export(self, mode: str) -> TaskExport:
        if mode == "expected":
            return TaskExport(
                mode=mode,
                postprocess=BinnedExpected(self.bin_centers, self.num_outputs, self.num_bins),
                metadata={"semantics": "regression"},
            )
        meta: dict[str, Any] = {
            "semantics": "binned_regression",
            "bin_centers": [float(v) for v in self.bin_centers.tolist()],
        }
        if mode == "softmax":
            return TaskExport(mode=mode, postprocess=BinnedSoftmax(self.num_outputs, self.num_bins), metadata=meta)
        if mode == "raw" and self.num_outputs > 1:
            meta["num_outputs"] = self.num_outputs
        resolved = super()._resolve_export(mode)
        return TaskExport(mode=resolved.mode, postprocess=resolved.postprocess, metadata=meta)

    def _metric_kwargs(self, *, view: str | None) -> dict[str, Any]:
        """Provide ``num_outputs`` for default regression metrics or ``num_classes`` for ``view='bins'``."""
        if view == "bins":
            # Local translation into TorchMetrics' dialect; TargetInfo.classes remains None.
            return {"num_classes": self.num_bins}
        return {"num_outputs": self.num_outputs}

    def _metric_inputs(
        self, model_output: ModelOutput, batch: Batch, stage: Stage, *, view: str | None
    ) -> MetricInputs | None:
        """Return decoded values vs. exact targets, or bin probabilities vs. the nearest bin."""
        del stage
        output, target = self._prepare_batch(model_output, batch)

        if view == "bins":
            logits = output.reshape(-1, self.num_bins)
            centers = self.bin_centers.to(device=target.device, dtype=torch.float32)
            nearest_bins = (centers - target.reshape(-1, 1)).abs().argmin(dim=1)
            row_indices = (
                torch.arange(len(batch), device=target.device).repeat_interleave(self.num_outputs)
                if self.num_outputs > 1
                else None
            )
            return MetricInputs(logits.softmax(dim=1, dtype=torch.float32), nearest_bins, row_indices=row_indices)

        predictions = self.predict(output)
        if self.num_outputs == 1:
            return MetricInputs(predictions.squeeze(1), target.squeeze(1))
        return MetricInputs(predictions, target)

    def _validate_loss(self, loss: nn.Module) -> None:
        expected_centers = self.bin_centers.cpu()
        for path, term in iter_loss_terms(loss):
            if not isinstance(term, BinnedRegressionLoss):
                raise ConfigError(
                    f"{self._context} requires BinnedRegressionLoss at {path}, "
                    f"got {type(term).__name__}. For continuous predictions use "
                    "{_target_: expectation, distance: {_target_: mse}}.",
                )
            actual_centers = term.bin_centers.cpu()
            if not torch.equal(actual_centers, expected_centers):
                raise ConfigError(
                    f"{self._context} at {path}: {type(term).__name__} bin_centers "
                    f"{actual_centers.tolist()} do not match task bin_centers {expected_centers.tolist()}.",
                )

    def _prepare_batch(self, model_output: ModelOutput, batch: Batch) -> tuple[Tensor, Tensor]:
        output = self._require_output(model_output, batch)
        self._validate_logits(output)
        target = _align_target(self._require_target(batch), (len(batch), self.num_outputs), context=self._context)
        return output, target

    def _validate_logits(self, logits: Tensor) -> None:
        expected_channels = self.num_outputs * self.num_bins
        if logits.ndim != 2 or logits.shape[1] != expected_channels:
            raise ModelError(
                f"{self._context} requires logits (B, {expected_channels}), got {tuple(logits.shape)}.",
            )


def _align_target(target: Tensor, expected: tuple[int, int], *, context: str) -> Tensor:
    """Align scalar and vector targets with the batch and output axes without rounding to the model dtype."""
    values = target.unsqueeze(1) if target.ndim == 1 else target
    if values.shape != expected:
        raise DataError(f"{context} target shape {tuple(target.shape)} does not match expected {expected}.")
    if target.dtype == torch.bool or target.is_complex():
        raise DataError(f"{context} requires real-valued targets, got {target.dtype}.")
    return values.float()


def _require_continuous_target(target_info: TargetInfo, *, context: str) -> int:
    if target_info.geometry is not Geometry.NONE:
        raise ConfigError(f"{context} requires a global target.")
    if target_info.classes is not None:
        raise ConfigError(
            f"{context} expects continuous targets without classes; use ContinuousEncoder instead.",
        )
    if target_info.num_outputs is None:
        raise ConfigError(f"{context} requires a target_encoder with num_outputs >= 1.")
    return target_info.num_outputs
