"""Classification tasks: multiclass, binary (1-logit), and multilabel."""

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


@task_registry.register("classification")
class ClassificationTask(Task):
    """Multiclass classification over global class logits.

    Args:
        target_info (TargetInfo): Target metadata from ``LabelEncoder``.
        weight (float): Nonnegative loss weight. Defaults to ``1.0``.
    """

    export_modes: ClassVar[tuple[str, ...]] = ("softmax", "raw")
    preview_kind: ClassVar[str | None] = "classification"

    def __init__(self, target_info: TargetInfo, *, weight: float = 1.0) -> None:
        super().__init__(target_info, weight=weight)
        if target_info.geometry is not Geometry.NONE:
            raise ConfigError(f"{self._context} requires a global target.")
        if target_info.open_set:
            raise ConfigError(f"{self._context} does not support open-set identity targets.")
        if target_info.num_classes is None or target_info.num_classes < 2:
            raise ConfigError(f"{self._context} requires a target_encoder with at least 2 classes.")
        if target_info.num_outputs is not None:
            raise ConfigError(f"{self._context} requires one class index per sample.")

    @property
    def output_info(self) -> TensorInfo:
        assert self.target_info.num_classes is not None
        return TensorInfo(Layout.GLOBAL, self.target_info.num_classes)

    def default_loss(self) -> nn.Module:
        ignore_index = self.target_info.ignore_index
        return CrossEntropyLoss() if ignore_index is None else CrossEntropyLoss(ignore_index=ignore_index)

    def loss_kwargs(self) -> dict[str, Any]:
        """Inject ``mode='multiclass'`` alongside standard target facts."""
        return {**super().loss_kwargs(), "mode": "multiclass"}

    def compute_loss(self, model_output: ModelOutput, batch: Batch, stage: Stage) -> TaskResult:
        """Compute unweighted classification loss."""
        logits, target = self._prepare_batch(model_output, batch)
        return self.apply_loss(logits, target)

    def predict(self, output: Tensor) -> Tensor:
        """Convert raw class logits to class probabilities via softmax."""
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
        """Convert soft MixUp/CutMix/Mosaic targets to hard class indices and skip zeroed ignore rows."""
        del stage, view
        logits, target = self._prepare_batch(model_output, batch)
        row_indices: Tensor | None = None
        if target.is_floating_point():
            valid_indices = (target.sum(dim=1) > 0.0).nonzero(as_tuple=False).squeeze(1)
            if valid_indices.numel() == 0:
                return None
            row_indices = valid_indices if valid_indices.numel() < len(batch) else None
            logits, target = logits[valid_indices], target[valid_indices].argmax(dim=1)
        return MetricInputs(self.predict(logits), target, row_indices=row_indices)

    def _prepare_batch(self, model_output: ModelOutput, batch: Batch) -> tuple[Tensor, Tensor]:
        logits = self._require_output(model_output, batch)
        num_classes = self.target_info.num_classes
        if logits.ndim != 2 or logits.shape[1] != num_classes:
            raise ModelError(f"{self._context} requires logits (B, {num_classes}), got {tuple(logits.shape)}.")
        target = self._require_target(batch)
        if target.is_floating_point() and target.shape == logits.shape:
            return logits, target
        if target.ndim != 1 or target.is_floating_point() or target.is_complex() or target.dtype == torch.bool:
            raise DataError(
                f"{self._context} requires integer targets (B,) or soft targets (B, {num_classes}), "
                f"got {tuple(target.shape)} with dtype {target.dtype}."
            )
        return logits, target.long()


@task_registry.register("binary_classification")
class BinaryClassificationTask(Task):
    """Binary classification using a single logit and binary cross-entropy.

    Floating targets are probabilities. Use an integer ``ignore_index`` or an all-zero
    two-column MixUp row to mark a missing label.

    Args:
        target_info (TargetInfo): Target metadata from ``LabelEncoder`` with exactly 2 classes.
        weight (float): Nonnegative loss weight. Defaults to ``1.0``.
    """

    export_modes: ClassVar[tuple[str, ...]] = ("sigmoid", "raw")
    preview_kind: ClassVar[str | None] = "binary_classification"

    def __init__(self, target_info: TargetInfo, *, weight: float = 1.0) -> None:
        super().__init__(target_info, weight=weight)
        if target_info.geometry is not Geometry.NONE:
            raise ConfigError(f"{self._context} requires a global target.")
        if target_info.open_set:
            raise ConfigError(f"{self._context} does not support open-set identity targets.")
        if target_info.num_classes != 2:
            raise ConfigError(
                f"{self._context} requires a target_encoder with exactly 2 classes, got {target_info.num_classes}.",
            )
        if target_info.num_outputs is not None:
            raise ConfigError(f"{self._context} requires one class index per sample.")

    @property
    def output_info(self) -> TensorInfo:
        return TensorInfo(Layout.GLOBAL, 1)

    def default_loss(self) -> nn.Module:
        return BinaryCrossEntropyLoss(ignore_index=self.target_info.ignore_index)

    def loss_kwargs(self) -> dict[str, Any]:
        """Inject ``mode='binary'`` alongside standard target facts."""
        return {**super().loss_kwargs(), "mode": "binary"}

    def compute_loss(self, model_output: ModelOutput, batch: Batch, stage: Stage) -> TaskResult:
        """Compute unweighted binary classification loss over ``(B, 1)`` logits."""
        logits, target = self._prepare_batch(model_output, batch)
        return self.apply_loss(logits, target)

    def predict(self, output: Tensor) -> Tensor:
        """Return positive-class probabilities in FP32."""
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
        """Threshold soft labels at 0.5. Integer labels retain ignore_index, zeroed MixUp rows are skipped."""
        del stage, view
        logits, target = self._prepare_batch(model_output, batch)
        probabilities = self.predict(logits).squeeze(1)
        row_indices: Tensor | None = None
        if target.ndim == 2 and target.shape[1] == 2:
            valid_indices = (target.sum(dim=1) > 0.0).nonzero(as_tuple=False).squeeze(1)
            if valid_indices.numel() == 0:
                return None
            row_indices = valid_indices if valid_indices.numel() < len(batch) else None
            probabilities, target = probabilities[valid_indices], target[valid_indices, 1]
        elif target.ndim == 2:
            target = target.squeeze(1)
        if target.is_floating_point():
            target = target >= 0.5
        return MetricInputs(probabilities, target.long(), row_indices=row_indices)

    def _validate_loss(self, loss: nn.Module) -> None:
        validate_supervised_loss(loss, context=self._context, binary=True)

    def _prepare_batch(self, model_output: ModelOutput, batch: Batch) -> tuple[Tensor, Tensor]:
        logits = self._require_output(model_output, batch)
        if logits.ndim != 2 or logits.shape[1] != 1:
            raise ModelError(f"{self._context} requires logits (B, 1), got {tuple(logits.shape)}.")
        target = self._require_target(batch)
        if (
            target.ndim == 1
            or target.shape == logits.shape
            or (target.is_floating_point() and target.shape == (len(batch), 2))
        ):
            return logits, target
        raise DataError(
            f"{self._context} requires targets (B,), (B, 1) or soft targets (B, 2), "
            f"got {tuple(target.shape)} with dtype {target.dtype}."
        )


@task_registry.register("multilabel")
class MultilabelTask(Task):
    """Independent per-label binary classification over global multi-hot targets.

    Args:
        target_info (TargetInfo): Target metadata from ``MultilabelEncoder``.
        weight (float): Nonnegative loss weight. Defaults to ``1.0``.
    """

    export_modes: ClassVar[tuple[str, ...]] = ("sigmoid", "raw")
    preview_kind: ClassVar[str | None] = "multilabel"

    def __init__(self, target_info: TargetInfo, *, weight: float = 1.0) -> None:
        super().__init__(target_info, weight=weight)
        if target_info.geometry is not Geometry.NONE:
            raise ConfigError(f"{self._context} requires a global target.")
        if target_info.open_set:
            raise ConfigError(f"{self._context} does not support open-set identity targets.")
        if target_info.num_classes is None or target_info.num_classes < 1:
            raise ConfigError(f"{self._context} requires a target_encoder with at least 1 label class.")
        if target_info.num_outputs != target_info.num_classes:
            raise ConfigError(f"{self._context} requires one output per class.")
        if target_info.ignore_index is not None:
            raise ConfigError(f"{self._context} does not support ignore_index.")

    @property
    def output_info(self) -> TensorInfo:
        assert self.target_info.num_classes is not None
        return TensorInfo(Layout.GLOBAL, self.target_info.num_classes)

    def default_loss(self) -> nn.Module:
        return nn.BCEWithLogitsLoss()

    def loss_kwargs(self) -> dict[str, Any]:
        """Inject ``mode='multilabel'`` alongside standard target facts."""
        return {**super().loss_kwargs(), "mode": "multilabel"}

    def compute_loss(self, model_output: ModelOutput, batch: Batch, stage: Stage) -> TaskResult:
        """Compute unweighted multilabel loss after checking ``(B, C)`` shape agreement."""
        logits, target = self._prepare_batch(model_output, batch)
        if not target.is_floating_point():
            target = target.float()
        return self.apply_loss(logits, target)

    def predict(self, output: Tensor) -> Tensor:
        """Return independent label probabilities in FP32."""
        return output.float().sigmoid()

    def _export_postprocess(self, mode: str) -> nn.Module | None:
        if mode == "sigmoid":
            return Sigmoid()
        return super()._export_postprocess(mode)

    def _export_metadata(self, mode: str) -> dict[str, Any]:
        del mode
        meta: dict[str, Any] = {"semantics": "multilabel"}
        if self.target_info.classes is not None:
            meta["classes"] = list(self.target_info.classes)
        return meta

    def _metric_kwargs(self, *, view: str | None) -> dict[str, Any]:
        """Provide the number of independent labels to TorchMetrics."""
        return {"num_labels": self.target_info.num_classes}

    def _metric_inputs(
        self, model_output: ModelOutput, batch: Batch, stage: Stage, *, view: str | None
    ) -> MetricInputs | None:
        """Threshold float multi-hot or soft MixUp targets to integer ``{0, 1}`` for TorchMetrics."""
        logits, target = self._prepare_batch(model_output, batch)
        return MetricInputs(self.predict(logits), (target >= 0.5).long())

    def _prepare_batch(self, model_output: ModelOutput, batch: Batch) -> tuple[Tensor, Tensor]:
        logits = self._require_output(model_output, batch)
        num_labels = self.target_info.num_classes
        if logits.ndim != 2 or logits.shape[1] != num_labels:
            raise ModelError(f"{self._context} requires logits (B, {num_labels}), got {tuple(logits.shape)}.")
        target = self._require_target(batch)
        if target.shape != logits.shape:
            raise DataError(f"{self._context} expects target shape {tuple(logits.shape)}, got {tuple(target.shape)}.")
        return logits, target
