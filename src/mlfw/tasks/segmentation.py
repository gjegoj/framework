"""Semantic segmentation tasks: multiclass and binary (1-logit) over dense masks."""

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
from mlfw.losses import BinaryCrossEntropyLoss, CrossEntropyLoss, validate_supervised_loss
from mlfw.tasks._export import Sigmoid, Softmax
from mlfw.tasks.base import MetricInputs, Task, TaskResult
from mlfw.tasks.registry import task_registry


@task_registry.register("segmentation")
class SegmentationTask(Task):
    """Multiclass semantic segmentation supervising spatial logits against ``(B, H, W)`` masks.

    Args:
        target_info (TargetInfo): Target metadata from ``MaskEncoder``.
        weight (float): Nonnegative loss weight. Defaults to ``1.0``.
    """

    export_modes: ClassVar[tuple[str, ...]] = ("softmax", "raw")
    preview_kind: ClassVar[str | None] = "segmentation"

    def __init__(self, target_info: TargetInfo, *, weight: float = 1.0) -> None:
        super().__init__(target_info, weight=weight)
        if target_info.geometry is not Geometry.MASK:
            raise ConfigError(f"{self._context} requires a target_encoder for a mask target.")
        if target_info.num_classes is None or target_info.num_classes < 2:
            raise ConfigError(f"{self._context} requires a target_encoder with at least 2 classes.")

    @property
    def output_info(self) -> TensorInfo:
        assert self.target_info.num_classes is not None
        return TensorInfo(Layout.SPATIAL, self.target_info.num_classes)

    def default_loss(self) -> nn.Module:
        ignore_index = self.target_info.ignore_index
        return CrossEntropyLoss() if ignore_index is None else CrossEntropyLoss(ignore_index=ignore_index)

    def loss_kwargs(self) -> dict[str, Any]:
        """Inject ``mode='multiclass'`` alongside standard target facts for SMP/custom losses."""
        return {**super().loss_kwargs(), "mode": "multiclass"}

    def compute_loss(self, model_output: ModelOutput, batch: Batch, stage: Stage) -> TaskResult:
        """Compute unweighted segmentation loss, validating spatial shapes and guarding all-ignored masks."""
        logits, mask = self._prepare_batch(model_output, batch)
        if self.target_info.ignore_index is not None and not (mask != self.target_info.ignore_index).any():
            self.require_loss()
            return TaskResult(loss=(logits * 0.0).sum())
        return self.apply_loss(logits, mask)

    def predict(self, output: Tensor) -> Tensor:
        """Convert spatial class logits ``(B, C, H, W)`` to per-pixel class probabilities."""
        return output.softmax(dim=1, dtype=torch.float32)

    def _export_postprocess(self, mode: str) -> nn.Module | None:
        if mode == "softmax":
            return Softmax(dim=1)
        return super()._export_postprocess(mode)

    def _export_metadata(self, mode: str) -> dict[str, Any]:
        del mode
        meta: dict[str, Any] = {"semantics": "multiclass"}
        if self.target_info.classes is not None:
            meta["classes"] = list(self.target_info.classes)
        return meta

    def _metric_kwargs(self, *, view: str | None) -> dict[str, Any]:
        """Provide ``num_classes`` and optional ``ignore_index`` to TorchMetrics."""
        kwargs: dict[str, Any] = {"num_classes": self.target_info.num_classes}
        if self.target_info.ignore_index is not None:
            kwargs["ignore_index"] = self.target_info.ignore_index
        return kwargs

    def _metric_inputs(
        self, model_output: ModelOutput, batch: Batch, stage: Stage, *, view: str | None
    ) -> MetricInputs | None:
        """Return per-pixel class probabilities and mask indices."""
        logits, mask = self._prepare_batch(model_output, batch)
        return MetricInputs(self.predict(logits), mask)

    def _prepare_batch(self, model_output: ModelOutput, batch: Batch) -> tuple[Tensor, Tensor]:
        logits = self._require_output(model_output, batch)
        mask = self._require_target(batch)
        _validate_mask_shapes(logits, mask, channels=self.output_info.channels, context=self._context)
        return logits, mask.long()


@task_registry.register("binary_segmentation")
class BinarySegmentationTask(Task):
    """Binary semantic segmentation supervising single-channel spatial logits against ``(B, H, W)`` masks.

    Args:
        target_info (TargetInfo): Target metadata from ``MaskEncoder`` with exactly 2 classes.
        weight (float): Nonnegative loss weight. Defaults to ``1.0``.
    """

    export_modes: ClassVar[tuple[str, ...]] = ("sigmoid", "raw")
    preview_kind: ClassVar[str | None] = "binary_segmentation"

    def __init__(self, target_info: TargetInfo, *, weight: float = 1.0) -> None:
        super().__init__(target_info, weight=weight)
        if target_info.geometry is not Geometry.MASK:
            raise ConfigError(f"{self._context} requires a target_encoder for a mask target.")
        if target_info.num_classes != 2:
            raise ConfigError(
                f"{self._context} requires a target_encoder with exactly 2 classes, got {target_info.num_classes}.",
            )

    @property
    def output_info(self) -> TensorInfo:
        return TensorInfo(Layout.SPATIAL, 1)

    def default_loss(self) -> nn.Module:
        return BinaryCrossEntropyLoss(ignore_index=self.target_info.ignore_index)

    def loss_kwargs(self) -> dict[str, Any]:
        """Inject ``mode='binary'`` alongside standard target facts for SMP/custom losses."""
        return {**super().loss_kwargs(), "mode": "binary"}

    def compute_loss(self, model_output: ModelOutput, batch: Batch, stage: Stage) -> TaskResult:
        """Compute unweighted binary segmentation loss, validating shapes and guarding all-ignored masks."""
        logits, mask = self._prepare_batch(model_output, batch)
        if self.target_info.ignore_index is not None and not (mask != self.target_info.ignore_index).any():
            self.require_loss()
            return TaskResult(loss=(logits * 0.0).sum())
        return self.apply_loss(logits, mask)

    def predict(self, output: Tensor) -> Tensor:
        """Convert single-channel spatial logits ``(B, 1, H, W)`` to FP32 foreground probabilities."""
        return output.float().sigmoid()

    def _export_postprocess(self, mode: str) -> nn.Module | None:
        if mode == "sigmoid":
            return Sigmoid()
        return super()._export_postprocess(mode)

    def _export_metadata(self, mode: str) -> dict[str, Any]:
        del mode
        meta: dict[str, Any] = {"semantics": "binary"}
        if self.target_info.classes is not None:
            meta["classes"] = list(self.target_info.classes)
        return meta

    def _metric_kwargs(self, *, view: str | None) -> dict[str, Any]:
        """Provide optional ``ignore_index`` without ``num_classes`` for binary TorchMetrics."""
        return {} if self.target_info.ignore_index is None else {"ignore_index": self.target_info.ignore_index}

    def _metric_inputs(
        self, model_output: ModelOutput, batch: Batch, stage: Stage, *, view: str | None
    ) -> MetricInputs | None:
        """Squeeze channel dimension ``(B, 1, H, W) -> (B, H, W)`` to match binary segmentation metrics."""
        logits, mask = self._prepare_batch(model_output, batch)
        return MetricInputs(self.predict(logits).squeeze(1), mask)

    def _validate_loss(self, loss: nn.Module) -> None:
        validate_supervised_loss(loss, context=self._context, binary=True)

    def _prepare_batch(self, model_output: ModelOutput, batch: Batch) -> tuple[Tensor, Tensor]:
        logits = self._require_output(model_output, batch)
        mask = self._require_target(batch)
        _validate_mask_shapes(logits, mask, channels=1, context=self._context)
        return logits, mask.long()


def _validate_mask_shapes(logits: Tensor, mask: Tensor, *, channels: int, context: str) -> None:
    if logits.ndim != 4 or logits.shape[1] != channels:
        raise ModelError(f"{context} requires logits (B, {channels}, H, W), got {tuple(logits.shape)}.")
    if mask.ndim != 3 or mask.is_floating_point() or mask.is_complex() or mask.dtype == torch.bool:
        raise DataError(
            f"{context} requires an integer mask (B, H, W), got {tuple(mask.shape)} with dtype {mask.dtype}."
        )
    if logits.shape[2:] != mask.shape[1:]:
        raise ModelError(
            f"{context} expects logits at mask resolution {tuple(mask.shape[1:])}, got {tuple(logits.shape[2:])}."
        )
