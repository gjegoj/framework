"""Classification tasks: multiclass, binary (1-logit), and multilabel."""

from __future__ import annotations

from typing import Any

from torch import Tensor, nn

from mlfw.core import Batch, ConfigError, Geometry, Layout, ModelError, ModelOutput, Stage, TargetInfo, TensorInfo
from mlfw.losses import BinaryCrossEntropyLoss, CrossEntropyLoss, validate_supervised_loss
from mlfw.tasks.base import Task, TaskResult
from mlfw.tasks.registry import task_registry


@task_registry.register("classification")
class ClassificationTask(Task):
    """Multiclass classification over global class logits.

    Args:
        target_info (TargetInfo): Target metadata from ``LabelEncoder``.
        weight (float): Nonnegative loss weight. Defaults to ``1.0``.
    """

    def __init__(self, target_info: TargetInfo, *, weight: float = 1.0) -> None:
        super().__init__(target_info, weight=weight)
        if target_info.geometry is not Geometry.NONE:
            raise ConfigError(f"{self.context} requires a global target.")
        if target_info.open_set:
            raise ConfigError(f"{self.context} does not support open-set identity targets.")
        if target_info.num_classes is None or target_info.num_classes < 2:
            raise ConfigError(f"{self.context} requires a target_encoder with at least 2 classes.")
        if target_info.num_outputs is not None:
            raise ConfigError(f"{self.context} requires one class index per sample.")

    @property
    def prediction_info(self) -> TensorInfo:
        assert self.target_info.num_classes is not None
        return TensorInfo(Layout.GLOBAL, self.target_info.num_classes)

    def default_loss(self) -> nn.Module:
        ignore_index = self.target_info.ignore_index
        return CrossEntropyLoss() if ignore_index is None else CrossEntropyLoss(ignore_index=ignore_index)

    def loss_context(self) -> dict[str, Any]:
        """Inject ``mode='multiclass'`` alongside standard target facts."""
        return {**super().loss_context(), "mode": "multiclass"}

    def compute(self, model_output: ModelOutput, batch: Batch, stage: Stage) -> TaskResult:
        """Compute unweighted classification loss."""
        logits, target = self._prepare_batch(model_output, batch)
        return self._evaluate_loss(logits, target)

    def predict(self, output: Tensor) -> Tensor:
        """Convert raw class logits to class probabilities via softmax."""
        return output.softmax(dim=1)

    def metric_context(self, *, view: str | None = None) -> dict[str, Any]:
        """Provide ``num_classes`` and optional ``ignore_index`` to TorchMetrics."""
        self.validate_metric_view(view)
        context: dict[str, Any] = {"num_classes": self.target_info.num_classes}
        if self.target_info.ignore_index is not None:
            context["ignore_index"] = self.target_info.ignore_index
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
        logits, target = self._prepare_batch(model_output, batch)
        if target.is_floating_point():
            valid = target.sum(dim=1) > 0.0
            if not valid.any():
                return None
            return logits[valid], target[valid].argmax(dim=1)
        return logits, target

    def _prepare_batch(self, model_output: ModelOutput, batch: Batch) -> tuple[Tensor, Tensor]:
        logits = self._require_output(model_output)
        num_classes = self.target_info.num_classes
        if logits.ndim != 2 or logits.shape[1] != num_classes:
            raise ModelError(f"{self.context} requires logits (B, {num_classes}), got {tuple(logits.shape)}.")
        return logits, self._require_target(batch)


@task_registry.register("binary_classification")
class BinaryClassificationTask(Task):
    """Binary classification using a single logit and binary cross-entropy.

    Args:
        target_info (TargetInfo): Target metadata from ``LabelEncoder`` with exactly 2 classes.
        weight (float): Nonnegative loss weight. Defaults to ``1.0``.
    """

    def __init__(self, target_info: TargetInfo, *, weight: float = 1.0) -> None:
        super().__init__(target_info, weight=weight)
        if target_info.geometry is not Geometry.NONE:
            raise ConfigError(f"{self.context} requires a global target.")
        if target_info.open_set:
            raise ConfigError(f"{self.context} does not support open-set identity targets.")
        if target_info.num_classes != 2:
            raise ConfigError(
                f"{self.context} requires a target_encoder with exactly 2 classes, got {target_info.num_classes}.",
            )
        if target_info.num_outputs is not None:
            raise ConfigError(f"{self.context} requires one class index per sample.")

    @property
    def prediction_info(self) -> TensorInfo:
        return TensorInfo(Layout.GLOBAL, 1)

    def default_loss(self) -> nn.Module:
        return BinaryCrossEntropyLoss(ignore_index=self.target_info.ignore_index)

    def loss_context(self) -> dict[str, Any]:
        """Inject ``mode='binary'`` alongside standard target facts."""
        return {**super().loss_context(), "mode": "binary"}

    def compute(self, model_output: ModelOutput, batch: Batch, stage: Stage) -> TaskResult:
        """Compute unweighted binary classification loss over ``(B, 1)`` logits."""
        logits, target = self._prepare_batch(model_output, batch)
        return self._evaluate_loss(logits, target)

    def predict(self, output: Tensor) -> Tensor:
        """Convert single-logit outputs to positive-class probabilities via sigmoid."""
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
        """Return positive-class probabilities and integer labels, including two-column MixUp targets."""
        self.validate_metric_view(view)
        if self.name not in model_output.outputs or self.name not in batch.targets:
            return None
        logits, target = self._prepare_batch(model_output, batch)
        probabilities = self.predict(logits).squeeze(1)
        if target.is_floating_point() and target.ndim == 2 and target.shape[1] == 2:
            valid = target.sum(dim=1) > 0.0
            if not valid.any():
                return None
            return probabilities[valid], (target[valid, 1] >= 0.5).long()
        if target.ndim == 2 and target.shape[1] == 1:
            target = target.squeeze(1)
        return probabilities, target.long()

    def _validate_loss(self, loss: nn.Module) -> None:
        validate_supervised_loss(loss, context=self.context, binary=True)

    def _prepare_batch(self, model_output: ModelOutput, batch: Batch) -> tuple[Tensor, Tensor]:
        logits = self._require_output(model_output)
        if logits.ndim != 2 or logits.shape[1] != 1:
            raise ModelError(f"{self.context} requires logits (B, 1), got {tuple(logits.shape)}.")
        return logits, self._require_target(batch)


@task_registry.register("multilabel")
class MultilabelTask(Task):
    """Independent per-label binary classification over global multi-hot targets.

    Args:
        target_info (TargetInfo): Target metadata from ``MultilabelEncoder``.
        weight (float): Nonnegative loss weight. Defaults to ``1.0``.
    """

    def __init__(self, target_info: TargetInfo, *, weight: float = 1.0) -> None:
        super().__init__(target_info, weight=weight)
        if target_info.geometry is not Geometry.NONE:
            raise ConfigError(f"{self.context} requires a global target.")
        if target_info.open_set:
            raise ConfigError(f"{self.context} does not support open-set identity targets.")
        if target_info.num_classes is None or target_info.num_classes < 1:
            raise ConfigError(f"{self.context} requires a target_encoder with at least 1 label class.")
        if target_info.num_outputs != target_info.num_classes:
            raise ConfigError(f"{self.context} requires one output per class.")

    @property
    def prediction_info(self) -> TensorInfo:
        assert self.target_info.num_classes is not None
        return TensorInfo(Layout.GLOBAL, self.target_info.num_classes)

    def default_loss(self) -> nn.Module:
        return nn.BCEWithLogitsLoss()

    def loss_context(self) -> dict[str, Any]:
        """Inject ``mode='multilabel'`` alongside standard target facts."""
        return {**super().loss_context(), "mode": "multilabel"}

    def compute(self, model_output: ModelOutput, batch: Batch, stage: Stage) -> TaskResult:
        """Compute unweighted multilabel loss after checking ``(B, C)`` shape agreement."""
        logits, target = self._prepare_batch(model_output, batch)
        if not target.is_floating_point():
            target = target.float()
        return self._evaluate_loss(logits, target)

    def predict(self, output: Tensor) -> Tensor:
        """Convert per-label logits to independent label probabilities via sigmoid."""
        return output.sigmoid()

    def metric_context(self, *, view: str | None = None) -> dict[str, Any]:
        """Provide ``num_labels`` and optional ``ignore_index`` to TorchMetrics."""
        self.validate_metric_view(view)
        context: dict[str, Any] = {"num_labels": self.target_info.num_classes}
        if self.target_info.ignore_index is not None:
            context["ignore_index"] = self.target_info.ignore_index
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
        logits, target = self._prepare_batch(model_output, batch)
        return self.predict(logits), (target >= 0.5).long()

    def _prepare_batch(self, model_output: ModelOutput, batch: Batch) -> tuple[Tensor, Tensor]:
        logits = self._require_output(model_output)
        target = self._require_target(batch)
        num_labels = self.target_info.num_classes
        if logits.ndim != 2 or logits.shape != target.shape or logits.shape[1] != num_labels:
            raise ModelError(
                f"{self.context} requires logits and targets of shape (B, {num_labels}), "
                f"got {tuple(logits.shape)} and {tuple(target.shape)}."
            )
        return logits, target
