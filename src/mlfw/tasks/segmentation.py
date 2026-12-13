"""Semantic segmentation tasks: multiclass and binary (1-logit) over dense masks."""

from __future__ import annotations

from typing import Any

from torch import Tensor, nn

from mlfw.core import Batch, ConfigError, Geometry, Layout, ModelError, ModelOutput, Stage, TargetInfo, TensorInfo
from mlfw.losses import BinaryCrossEntropyLoss, CrossEntropyLoss, validate_supervised_loss
from mlfw.tasks.base import Task, TaskResult
from mlfw.tasks.registry import task_registry


@task_registry.register("segmentation")
class SegmentationTask(Task):
    """Multiclass semantic segmentation supervising spatial logits against ``(B, H, W)`` masks.

    Args:
        target_info (TargetInfo): Target metadata from ``MaskEncoder``.
        weight (float): Nonnegative loss weight. Defaults to ``1.0``.
    """

    def __init__(self, target_info: TargetInfo, *, weight: float = 1.0) -> None:
        super().__init__(target_info, weight=weight)
        if target_info.geometry is not Geometry.MASK:
            raise ConfigError(f"{self.context} requires a target_encoder for a mask target.")
        if target_info.num_classes is None or target_info.num_classes < 2:
            raise ConfigError(f"{self.context} requires a target_encoder with at least 2 classes.")

    @property
    def prediction_info(self) -> TensorInfo:
        assert self.target_info.num_classes is not None
        return TensorInfo(Layout.SPATIAL, self.target_info.num_classes)

    def default_loss(self) -> nn.Module:
        ignore_index = self.target_info.ignore_index
        return CrossEntropyLoss() if ignore_index is None else CrossEntropyLoss(ignore_index=ignore_index)

    def loss_context(self) -> dict[str, Any]:
        """Inject ``mode='multiclass'`` alongside standard target facts for SMP/custom losses."""
        return {**super().loss_context(), "mode": "multiclass"}

    def compute(self, model_output: ModelOutput, batch: Batch, stage: Stage) -> TaskResult:
        """Compute unweighted segmentation loss, validating spatial shapes and guarding all-ignored masks."""
        logits = self._require_output(model_output)
        mask = self._require_target(batch)
        _validate_mask_shapes(logits, mask, channels=self.prediction_info.channels, context=self.context)
        if self.target_info.ignore_index is not None and not (mask != self.target_info.ignore_index).any():
            self.require_loss()
            return TaskResult(loss=(logits * 0.0).sum())
        return self._evaluate_loss(logits, mask)

    def predict(self, output: Tensor) -> Tensor:
        """Convert spatial class logits ``(B, C, H, W)`` to per-pixel class probabilities."""
        return output.softmax(dim=1)

    def metric_context(self, *, view: str | None = None) -> dict[str, Any]:
        """Provide ``num_classes`` and optional ``ignore_index`` to TorchMetrics."""
        self.validate_metric_view(view)
        context: dict[str, Any] = {"num_classes": self.target_info.num_classes}
        if self.target_info.ignore_index is not None:
            context["ignore_index"] = self.target_info.ignore_index
        return context


@task_registry.register("binary_segmentation")
class BinarySegmentationTask(Task):
    """Binary semantic segmentation supervising single-channel spatial logits against ``(B, H, W)`` masks.

    Args:
        target_info (TargetInfo): Target metadata from ``MaskEncoder`` with exactly 2 classes.
        weight (float): Nonnegative loss weight. Defaults to ``1.0``.
    """

    def __init__(self, target_info: TargetInfo, *, weight: float = 1.0) -> None:
        super().__init__(target_info, weight=weight)
        if target_info.geometry is not Geometry.MASK:
            raise ConfigError(f"{self.context} requires a target_encoder for a mask target.")
        if target_info.num_classes != 2:
            raise ConfigError(
                f"{self.context} requires a target_encoder with exactly 2 classes, got {target_info.num_classes}.",
            )

    @property
    def prediction_info(self) -> TensorInfo:
        return TensorInfo(Layout.SPATIAL, 1)

    def default_loss(self) -> nn.Module:
        return BinaryCrossEntropyLoss(ignore_index=self.target_info.ignore_index)

    def loss_context(self) -> dict[str, Any]:
        """Inject ``mode='binary'`` alongside standard target facts for SMP/custom losses."""
        return {**super().loss_context(), "mode": "binary"}

    def compute(self, model_output: ModelOutput, batch: Batch, stage: Stage) -> TaskResult:
        """Compute unweighted binary segmentation loss, validating shapes and guarding all-ignored masks."""
        logits, mask = self._prepare_batch(model_output, batch)
        if self.target_info.ignore_index is not None and not (mask != self.target_info.ignore_index).any():
            self.require_loss()
            return TaskResult(loss=(logits * 0.0).sum())
        return self._evaluate_loss(logits, mask)

    def predict(self, output: Tensor) -> Tensor:
        """Convert single-channel spatial logits ``(B, 1, H, W)`` to foreground probabilities."""
        return output.sigmoid()

    def metric_context(self, *, view: str | None = None) -> dict[str, Any]:
        """Provide optional ``ignore_index`` without ``num_classes`` for binary TorchMetrics."""
        self.validate_metric_view(view)
        return {} if self.target_info.ignore_index is None else {"ignore_index": self.target_info.ignore_index}

    def metric_inputs(
        self,
        model_output: ModelOutput,
        batch: Batch,
        stage: Stage,
        *,
        view: str | None = None,
    ) -> tuple[Tensor, Tensor] | None:
        """Squeeze channel dimension ``(B, 1, H, W) -> (B, H, W)`` to match binary segmentation metrics."""
        self.validate_metric_view(view)
        if self.name not in model_output.outputs or self.name not in batch.targets:
            return None
        logits, mask = self._prepare_batch(model_output, batch)
        return self.predict(logits).squeeze(1), mask

    def _validate_loss(self, loss: nn.Module) -> None:
        validate_supervised_loss(loss, context=self.context, binary=True)

    def _prepare_batch(self, model_output: ModelOutput, batch: Batch) -> tuple[Tensor, Tensor]:
        logits = self._require_output(model_output)
        mask = self._require_target(batch)
        _validate_mask_shapes(logits, mask, channels=1, context=self.context)
        return logits, mask


def _validate_mask_shapes(logits: Tensor, mask: Tensor, *, channels: int, context: str) -> None:
    if (
        logits.ndim != 4
        or logits.shape[1] != channels
        or mask.ndim != 3
        or logits.shape[0] != mask.shape[0]
        or logits.shape[2:] != mask.shape[1:]
    ):
        raise ModelError(
            f"{context} requires logits (B, {channels}, H, W) and a mask (B, H, W) "
            f"with matching batch size and resolution. Got {tuple(logits.shape)} and {tuple(mask.shape)}."
        )
