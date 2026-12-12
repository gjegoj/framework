"""Framework-owned task extension point."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar

from torch import Tensor, nn

from mlfw.core import Batch, ConfigError, ModelError, ModelOutput, Stage, TargetInfo, TensorInfo
from mlfw.losses import CompositeLoss, validate_supervised_loss


@dataclass(frozen=True, slots=True)
class TaskResult:
    """Output of one task evaluation."""

    loss: Tensor
    metrics: dict[str, float | Tensor] = field(default_factory=dict)


class Task(nn.Module, ABC):
    """A named, weighted trainable task owning its loss module and model/metric contracts.

    Args:
        target_info (TargetInfo): Task name and metadata for the corresponding batch target, if present.
        weight (float): Nonnegative loss weight applied when summing tasks in multi-task runs. Defaults to ``1.0``.
    """

    loss: nn.Module
    metric_views: ClassVar[tuple[str, ...]] = ()
    """Additional metric views selectable by name; omitting ``view`` uses the task default."""

    def __init__(self, target_info: TargetInfo, weight: float = 1.0) -> None:
        super().__init__()
        if not isinstance(target_info, TargetInfo):
            raise ConfigError(f"Expected TargetInfo, got {type(target_info).__name__}.")
        self.target_info = target_info
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight < 0:
            raise ConfigError(f"Task '{self.name}': weight must be a finite nonnegative number, got {weight!r}.")
        self.weight = weight

    @property
    def name(self) -> str:
        """Key shared by the task, model output and any encoded target."""
        return self.target_info.name

    def resolve_inputs(self, *, group_size: int, named: bool) -> None:
        """Accept one image per sample by default. Grouped tasks distinguish named inputs from repeated views."""
        if group_size != 1 or named:
            raise ConfigError(f"Task '{self.name}' does not support multiple model.inputs or repeated views.")

    def set_loss(self, loss: nn.Module) -> None:
        """Check task compatibility. Rebuild the experiment for changes to sampling or optimizer parameters."""
        if not isinstance(loss, nn.Module):
            raise ConfigError(f"Task '{self.name}': loss must be a torch.nn.Module, got {type(loss).__name__}.")
        self._validate_loss(loss)
        self.loss = loss

    @property
    @abstractmethod
    def prediction_info(self) -> TensorInfo:
        """Layout and channel count required from the model head."""

    def loss_context(self) -> dict[str, Any]:
        """Extra keyword arguments injected into loss constructors for this task."""
        target = self.target_info
        context: dict[str, Any] = {}
        if target.ignore_index is not None:
            context["ignore_index"] = target.ignore_index
        if target.num_classes is not None:
            context["num_classes"] = target.num_classes
        return context

    @abstractmethod
    def compute(self, model_output: ModelOutput, batch: Batch, stage: Stage) -> TaskResult:
        """Compute this task's unweighted loss and optional per-step scalar metrics."""

    @abstractmethod
    def predict(self, logits: Tensor) -> Tensor:
        """Convert raw head outputs into user-facing predictions (probabilities, values, or embeddings)."""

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

    def metric_context(self, *, view: str | None = None) -> dict[str, Any]:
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

    def _validate_loss(self, loss: nn.Module) -> None:
        validate_supervised_loss(loss, context=f"Task '{self.name}'")

    def _require_loss(self) -> None:
        if not hasattr(self, "loss"):
            raise ConfigError(f"Task '{self.name}' requires loss=... or set_loss() before compute().")

    def _evaluate_loss(self, *inputs: Tensor | None) -> TaskResult:
        if isinstance(self.loss, CompositeLoss):
            outputs, targets = inputs
            assert isinstance(outputs, Tensor) and isinstance(targets, Tensor)
            total, components = self.loss.forward_with_components(outputs, targets)
            return TaskResult(loss=total, metrics=dict(components))
        loss = self.loss(*inputs)
        if not isinstance(loss, Tensor) or loss.ndim != 0:
            actual = f"shape {tuple(loss.shape)}" if isinstance(loss, Tensor) else type(loss).__name__
            raise ModelError(
                f"Task '{self.name}' loss ({type(self.loss).__name__}) must return a scalar (0D) tensor, got {actual}.",
            )
        return TaskResult(loss=loss)
