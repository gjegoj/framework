"""Framework-owned task extension point."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from torch import Tensor, nn

from mlfw.core import Batch, ConfigError, ModelOutput, Stage, TargetInfo, TensorInfo
from mlfw.losses import CompositeLoss


def reject_raw_bce(loss: nn.Module, *, context: str) -> None:
    """Refuse raw ``torch.nn.BCEWithLogitsLoss`` (directly or inside ``CompositeLoss``) on binary tasks."""
    children = list(loss.losses.values()) if isinstance(loss, CompositeLoss) else [loss]
    if any(isinstance(child, nn.BCEWithLogitsLoss) for child in children):
        raise ConfigError(
            f"{context} does not accept raw torch.nn.BCEWithLogitsLoss "
            "(no ignore_index or shape alignment); use '_target_: bce' (BinaryCrossEntropyLoss) instead.",
        )


@dataclass(frozen=True, slots=True)
class TaskResult:
    """Output of one task evaluation."""

    loss: Tensor
    metrics: dict[str, float | Tensor] = field(default_factory=dict)


class Task(nn.Module, ABC):
    """A named, weighted trainable task owning its loss module and model/metric contracts.

    Args:
        name (str): Unique task identifier matching its model output and target keys.
        weight (float): Scalar loss weight applied when summing tasks in multi-task runs. Defaults to ``1.0``.
    """

    loss: nn.Module

    def __init__(self, name: str, weight: float = 1.0) -> None:
        super().__init__()
        self.name = name
        self.weight = weight

    def _validate_loss(self, loss: nn.Module) -> None:
        if not isinstance(loss, nn.Module):
            raise ConfigError(f"Task '{self.name}': loss must be a torch.nn.Module, got {type(loss).__name__}.")

    def set_loss(self, loss: nn.Module) -> None:
        """Replace this task's loss module after validating compatibility."""
        self._validate_loss(loss)
        self.loss = loss

    def loss_context(self, target: TargetInfo) -> dict[str, Any]:
        """Extra keyword arguments injected into loss constructors for this task."""
        context: dict[str, Any] = {}
        if target.ignore_index is not None:
            context["ignore_index"] = target.ignore_index
        if target.num_classes is not None:
            context["num_classes"] = target.num_classes
        return context

    def metric_context(self, target: TargetInfo) -> dict[str, Any]:
        """Extra keyword arguments injected into TorchMetrics constructors for this task."""
        return {}

    def metric_inputs(self, model_output: ModelOutput, batch: Batch, stage: Stage) -> tuple[Tensor, Tensor] | None:
        """Return ``(predictions, targets)`` for metric updates on ``stage``, or ``None`` to skip."""
        if self.name not in model_output.outputs or self.name not in batch.targets:
            return None
        return model_output.outputs[self.name], batch.targets[self.name]

    def _evaluate_loss(self, logits: Tensor, target: Tensor) -> TaskResult:
        if isinstance(self.loss, CompositeLoss):
            total, components = self.loss.forward_with_components(logits, target)
            return TaskResult(loss=total, metrics=dict(components))
        return TaskResult(loss=self.loss(logits, target))

    @abstractmethod
    def prediction_info(self, target: TargetInfo) -> TensorInfo:
        """Derive the required prediction layout and output channel count from target metadata."""

    @abstractmethod
    def compute(self, model_output: ModelOutput, batch: Batch, stage: Stage) -> TaskResult:
        """Compute this task's unweighted loss and optional per-step scalar metrics."""

    @abstractmethod
    def predict(self, logits: Tensor) -> Tensor:
        """Convert raw head outputs into user-facing predictions (probabilities, values, or embeddings)."""
