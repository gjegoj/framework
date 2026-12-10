"""Classification tasks: multiclass, binary (1-logit), and multilabel."""

from __future__ import annotations

from typing import Any

from torch import Tensor, nn

from mlfw.core import Batch, ConfigError, Geometry, Layout, ModelError, ModelOutput, Stage, TargetInfo, TensorInfo
from mlfw.losses import BinaryCrossEntropyLoss, CrossEntropyLoss
from mlfw.tasks.base import Task, TaskResult, reject_raw_bce
from mlfw.tasks.registry import task_registry


@task_registry.register("classification")
class ClassificationTask(Task):
    """Multiclass classification over global class logits.

    Args:
        name (str): Task name injected from config.
        target_info (TargetInfo): Target metadata from ``LabelEncoder``.
        weight (float): Multi-task loss weight. Defaults to ``1.0``.
        loss (nn.Module | None): Optional custom loss; defaults to ``CrossEntropyLoss``.
    """

    def __init__(
        self,
        name: str,
        target_info: TargetInfo,
        weight: float = 1.0,
        loss: nn.Module | None = None,
    ) -> None:
        super().__init__(name=name, weight=weight)
        self.prediction_info(target_info)
        self.ignore_index = target_info.ignore_index
        if loss is None:
            loss = (
                CrossEntropyLoss()
                if target_info.ignore_index is None
                else CrossEntropyLoss(ignore_index=target_info.ignore_index)
            )
        self.loss = loss

    def prediction_info(self, target: TargetInfo) -> TensorInfo:
        """Require a global closed-set target with at least 2 classes."""
        if target.geometry is not Geometry.NONE:
            raise ConfigError(f"ClassificationTask '{self.name}' requires a global target.")
        if target.open_set:
            raise ConfigError(f"ClassificationTask '{self.name}' does not support open-set identity targets.")
        if target.num_classes is None or target.num_classes < 2:
            raise ConfigError(f"ClassificationTask '{self.name}' requires TargetInfo with at least 2 classes.")
        return TensorInfo(Layout.GLOBAL, target.num_classes)

    def loss_context(self, target: TargetInfo) -> dict[str, Any]:
        """Inject ``mode='multiclass'`` alongside standard target facts."""
        return {**super().loss_context(target), "mode": "multiclass"}

    def metric_context(self, target: TargetInfo, *, view: str | None = None) -> dict[str, Any]:
        """Provide ``num_classes`` and optional ``ignore_index`` to TorchMetrics."""
        self.validate_metric_view(view)
        context: dict[str, Any] = {"num_classes": target.num_classes}
        if target.ignore_index is not None:
            context["ignore_index"] = target.ignore_index
        return context

    def metric_inputs(
        self,
        model_output: ModelOutput,
        batch: Batch,
        stage: Stage,
        *,
        view: str | None = None,
    ) -> tuple[Tensor, Tensor] | None:
        """Convert soft MixUp/CutMix/Mosaic targets to hard class indices and skip zeroed ignore rows."""
        self.validate_metric_view(view)
        if self.name not in model_output.outputs or self.name not in batch.targets:
            return None
        logits = model_output.outputs[self.name]
        target = batch.targets[self.name]
        if target.is_floating_point():
            valid = target.sum(dim=1) > 0.0
            if not valid.any():
                return None
            return logits[valid], target[valid].argmax(dim=1)
        return logits, target

    def compute(self, model_output: ModelOutput, batch: Batch, stage: Stage) -> TaskResult:
        """Compute unweighted classification loss."""
        return self._evaluate_loss(model_output.outputs[self.name], batch.targets[self.name])

    def predict(self, logits: Tensor) -> Tensor:
        """Convert raw class logits to class probabilities via softmax."""
        return logits.softmax(dim=1)


@task_registry.register("binary_classification")
class BinaryClassificationTask(Task):
    """Binary classification using a single logit and binary cross-entropy.

    Args:
        name (str): Task name injected from config.
        target_info (TargetInfo): Target metadata from ``LabelEncoder`` with exactly 2 classes.
        weight (float): Multi-task loss weight. Defaults to ``1.0``.
        loss (nn.Module | None): Optional custom loss; defaults to ``BinaryCrossEntropyLoss``.
    """

    def __init__(
        self,
        name: str,
        target_info: TargetInfo,
        weight: float = 1.0,
        loss: nn.Module | None = None,
    ) -> None:
        super().__init__(name=name, weight=weight)
        self.prediction_info(target_info)
        self.ignore_index = target_info.ignore_index
        self.set_loss(loss if loss is not None else BinaryCrossEntropyLoss(ignore_index=target_info.ignore_index))

    def _validate_loss(self, loss: nn.Module) -> None:
        super()._validate_loss(loss)
        reject_raw_bce(loss, context=f"BinaryClassificationTask '{self.name}'")

    def prediction_info(self, target: TargetInfo) -> TensorInfo:
        """Require a global closed-set target with exactly 2 classes and emit 1 output logit."""
        if target.geometry is not Geometry.NONE:
            raise ConfigError(f"BinaryClassificationTask '{self.name}' requires a global target.")
        if target.open_set:
            raise ConfigError(f"BinaryClassificationTask '{self.name}' does not support open-set identity targets.")
        if target.num_classes != 2:
            raise ConfigError(
                f"BinaryClassificationTask '{self.name}' requires exactly 2 classes, got {target.num_classes}.",
            )
        return TensorInfo(Layout.GLOBAL, 1)

    def loss_context(self, target: TargetInfo) -> dict[str, Any]:
        """Inject ``mode='binary'`` alongside standard target facts."""
        return {**super().loss_context(target), "mode": "binary"}

    def metric_context(self, target: TargetInfo, *, view: str | None = None) -> dict[str, Any]:
        """Provide optional ``ignore_index`` without ``num_classes`` for binary TorchMetrics."""
        self.validate_metric_view(view)
        return {} if target.ignore_index is None else {"ignore_index": target.ignore_index}

    def metric_inputs(
        self,
        model_output: ModelOutput,
        batch: Batch,
        stage: Stage,
        *,
        view: str | None = None,
    ) -> tuple[Tensor, Tensor] | None:
        """Return 1D logits and integer binary targets, handling 2-column MixUp soft targets."""
        self.validate_metric_view(view)
        if self.name not in model_output.outputs or self.name not in batch.targets:
            return None
        logits = model_output.outputs[self.name]
        if logits.ndim != 2 or logits.shape[1] != 1:
            raise ModelError(
                f"BinaryClassificationTask '{self.name}' requires logits (B, 1), got {tuple(logits.shape)}.",
            )
        probs = self.predict(logits).squeeze(1)
        target = batch.targets[self.name]
        if target.is_floating_point() and target.ndim == 2 and target.shape[1] == 2:
            valid = target.sum(dim=1) > 0.0
            if not valid.any():
                return None
            return probs[valid], (target[valid, 1] >= 0.5).long()
        if target.ndim == 2 and target.shape[1] == 1:
            target = target.squeeze(1)
        return probs, target.long()

    def compute(self, model_output: ModelOutput, batch: Batch, stage: Stage) -> TaskResult:
        """Compute unweighted binary classification loss over ``(B, 1)`` logits."""
        logits = model_output.outputs[self.name]
        if logits.ndim != 2 or logits.shape[1] != 1:
            raise ModelError(
                f"BinaryClassificationTask '{self.name}' requires logits (B, 1), got {tuple(logits.shape)}.",
            )
        return self._evaluate_loss(logits, batch.targets[self.name])

    def predict(self, logits: Tensor) -> Tensor:
        """Convert single-logit outputs to positive-class probabilities via sigmoid."""
        return logits.sigmoid()


@task_registry.register("multilabel")
class MultilabelTask(Task):
    """Independent per-label binary classification over global multi-hot targets.

    Args:
        name (str): Task name injected from config.
        target_info (TargetInfo): Target metadata from ``MultilabelEncoder``.
        weight (float): Multi-task loss weight. Defaults to ``1.0``.
        loss (nn.Module | None): Optional custom loss; defaults to ``BCEWithLogitsLoss``.
    """

    def __init__(
        self,
        name: str,
        target_info: TargetInfo,
        weight: float = 1.0,
        loss: nn.Module | None = None,
    ) -> None:
        super().__init__(name=name, weight=weight)
        self.num_labels = self.prediction_info(target_info).channels
        self.loss = loss if loss is not None else nn.BCEWithLogitsLoss()

    def prediction_info(self, target: TargetInfo) -> TensorInfo:
        """Require a global closed-set target with a declared label vocabulary."""
        if target.geometry is not Geometry.NONE:
            raise ConfigError(f"MultilabelTask '{self.name}' requires a global target.")
        if target.open_set:
            raise ConfigError(f"MultilabelTask '{self.name}' does not support open-set identity targets.")
        if target.num_classes is None or target.num_classes < 1:
            raise ConfigError(f"MultilabelTask '{self.name}' requires TargetInfo with at least 1 label class.")
        return TensorInfo(Layout.GLOBAL, target.num_classes)

    def loss_context(self, target: TargetInfo) -> dict[str, Any]:
        """Inject ``mode='multilabel'`` alongside standard target facts."""
        return {**super().loss_context(target), "mode": "multilabel"}

    def metric_context(self, target: TargetInfo, *, view: str | None = None) -> dict[str, Any]:
        """Provide ``num_labels`` and optional ``ignore_index`` to TorchMetrics."""
        self.validate_metric_view(view)
        context: dict[str, Any] = {"num_labels": target.num_classes}
        if target.ignore_index is not None:
            context["ignore_index"] = target.ignore_index
        return context

    def metric_inputs(
        self,
        model_output: ModelOutput,
        batch: Batch,
        stage: Stage,
        *,
        view: str | None = None,
    ) -> tuple[Tensor, Tensor] | None:
        """Threshold float multi-hot or soft MixUp targets to integer ``{0, 1}`` for TorchMetrics."""
        self.validate_metric_view(view)
        if self.name not in model_output.outputs or self.name not in batch.targets:
            return None
        logits = model_output.outputs[self.name]
        target = batch.targets[self.name]
        return self.predict(logits), (target >= 0.5).long()

    def compute(self, model_output: ModelOutput, batch: Batch, stage: Stage) -> TaskResult:
        """Compute unweighted multilabel loss after checking ``(B, C)`` shape agreement."""
        logits = model_output.outputs[self.name]
        target = batch.targets[self.name]
        if logits.ndim != 2 or logits.shape != target.shape or logits.shape[1] != self.num_labels:
            raise ModelError(
                f"MultilabelTask '{self.name}' requires logits and targets of shape (B, {self.num_labels}); "
                f"got {tuple(logits.shape)} and {tuple(target.shape)}.",
            )
        return self._evaluate_loss(logits, target.to(dtype=logits.dtype))

    def predict(self, logits: Tensor) -> Tensor:
        """Convert per-label logits to independent label probabilities via sigmoid."""
        return logits.sigmoid()
