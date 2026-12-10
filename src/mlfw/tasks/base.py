"""Framework-owned task extension point."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar

from torch import Tensor, nn

from mlfw.core import Batch, ConfigError, ModelError, ModelOutput, Stage, TargetInfo, TensorInfo
from mlfw.losses import CompositeLoss, iter_loss_terms


def reject_raw_bce(loss: nn.Module, *, context: str) -> None:
    """Refuse raw ``torch.nn.BCEWithLogitsLoss`` (directly or inside ``CompositeLoss``) on binary tasks."""
    if any(isinstance(term, nn.BCEWithLogitsLoss) for _, term in iter_loss_terms(loss)):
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
    metric_views: ClassVar[tuple[str, ...]] = ()
    """Additional metric views selectable by name; omitting ``view`` uses the task default."""

    def __init__(self, name: str, weight: float = 1.0) -> None:
        super().__init__()
        self.name = name
        self.weight = weight

    def validate_metric_view(self, view: str | None) -> None:
        """Reject any named metric view not declared in ``metric_views``."""
        if view is None or view in self.metric_views:
            return
        if not self.metric_views:
            raise ConfigError(
                f"Task '{self.name}' ({type(self).__name__}) declares no named metric views; got view={view!r}.",
            )
        raise ConfigError(
            f"Task '{self.name}' ({type(self).__name__}) has no metric view {view!r}; "
            f"available: {list(self.metric_views)}.",
        )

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

    def metric_context(self, target: TargetInfo, *, view: str | None = None) -> dict[str, Any]:
        """Extra keyword arguments injected into TorchMetrics constructors for this task."""
        self.validate_metric_view(view)
        return {}

    def metric_inputs(
        self,
        model_output: ModelOutput,
        batch: Batch,
        stage: Stage,
        *,
        view: str | None = None,
    ) -> tuple[Tensor, Tensor] | None:
        """Return ``(predictions, targets)`` for metric updates on ``stage``, or ``None`` to skip."""
        self.validate_metric_view(view)
        if self.name not in model_output.outputs or self.name not in batch.targets:
            return None
        return model_output.outputs[self.name], batch.targets[self.name]

    def _evaluate_loss(self, logits: Tensor, target: Tensor) -> TaskResult:
        if isinstance(self.loss, CompositeLoss):
            total, components = self.loss.forward_with_components(logits, target)
            return TaskResult(loss=total, metrics=dict(components))
        loss: Tensor = self.loss(logits, target)
        if loss.ndim != 0:
            raise ModelError(
                f"Task '{self.name}' loss ({type(self.loss).__name__}) must return a scalar (0D) tensor, "
                f"got shape {tuple(loss.shape)}.",
            )
        return TaskResult(loss=loss)

    @abstractmethod
    def prediction_info(self, target: TargetInfo) -> TensorInfo:
        """Derive the required prediction layout and output channel count from target metadata."""

    @abstractmethod
    def compute(self, model_output: ModelOutput, batch: Batch, stage: Stage) -> TaskResult:
        """Compute this task's unweighted loss and optional per-step scalar metrics."""

    @abstractmethod
    def predict(self, logits: Tensor) -> Tensor:
        """Convert raw head outputs into user-facing predictions (probabilities, values, or embeddings)."""
