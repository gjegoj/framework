"""Continuous scalar and multi-output regression task."""

from __future__ import annotations

from typing import Any

from torch import Tensor, nn

from mlfw.core import Batch, ConfigError, Geometry, Layout, ModelError, ModelOutput, Stage, TargetInfo, TensorInfo
from mlfw.tasks.base import Task, TaskResult
from mlfw.tasks.registry import task_registry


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
        self.loss = loss if loss is not None else nn.MSELoss()

    def prediction_info(self, target: TargetInfo) -> TensorInfo:
        """Require a global continuous target (no class vocabulary) with ``num_outputs >= 1``."""
        if target.geometry is not Geometry.NONE:
            raise ConfigError(f"RegressionTask '{self.name}' requires a global target.")
        if target.classes is not None:
            raise ConfigError(
                f"RegressionTask '{self.name}' expects continuous targets without classes; "
                "use ContinuousEncoder instead of categorical encoders.",
            )
        if target.num_outputs is None or target.num_outputs < 1:
            raise ConfigError(f"RegressionTask '{self.name}' requires TargetInfo.num_outputs >= 1.")
        return TensorInfo(Layout.GLOBAL, target.num_outputs)

    def metric_context(self, target: TargetInfo) -> dict[str, Any]:
        """Provide ``num_outputs`` to regression TorchMetrics that accept it."""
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

    def metric_inputs(self, model_output: ModelOutput, batch: Batch, stage: Stage) -> tuple[Tensor, Tensor] | None:
        """Return shape-aligned ``(predictions, targets)`` for regression metrics."""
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
