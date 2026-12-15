"""Framework-owned task extension point."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar

from torch import Tensor, nn

from mlfw.core import Batch, ConfigError, DataError, ModelError, ModelOutput, Stage, TargetInfo, TensorInfo
from mlfw.losses import CompositeLoss, validate_supervised_loss


@dataclass(frozen=True, slots=True)
class TaskResult:
    """Output of one task evaluation."""

    loss: Tensor
    metrics: dict[str, float | Tensor] = field(default_factory=dict)


class Task(nn.Module, ABC):
    """A named, weighted trainable task owning its loss module and model/metric contracts.

    Call ``set_loss()`` for the default or ``set_loss(module)`` for a custom loss before training.
    Prediction and metadata are available without a loss.

    Args:
        target_info (TargetInfo): Task name and metadata for the corresponding batch target, if present.
        weight (float): Nonnegative loss weight applied when summing tasks in multi-task runs. Defaults to ``1.0``.
    """

    metric_views: ClassVar[tuple[str, ...]] = ()
    """Additional metric views selectable by name; omitting ``view`` uses the task default."""

    def __init__(self, target_info: TargetInfo, *, weight: float = 1.0) -> None:
        super().__init__()
        if not isinstance(target_info, TargetInfo):
            raise ConfigError(f"Expected TargetInfo, got {type(target_info).__name__}.")
        self.target_info = target_info
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight < 0:
            raise ConfigError(f"{self.context}: weight must be a finite nonnegative number, got {weight!r}.")
        self.weight = weight
        self.loss: nn.Module | None = None

    @property
    def name(self) -> str:
        """Key shared by the task, model output and any encoded target."""
        return self.target_info.name

    @property
    def context(self) -> str:
        """Concrete task class and configured name for error messages."""
        return f"{type(self).__name__} '{self.name}'"

    def resolve_inputs(self, *, group_size: int, named: bool) -> None:
        """Accept one image per sample by default. Grouped tasks distinguish named inputs from repeated views."""
        if group_size != 1 or named:
            raise ConfigError(f"{self.context} does not support multiple model.inputs or repeated views.")

    @property
    @abstractmethod
    def prediction_info(self) -> TensorInfo:
        """Layout and channel count required from the model head."""

    def default_loss(self) -> nn.Module:
        """Build a fresh default loss when the task has one."""
        raise ConfigError(f"{self.context} requires an explicit loss.")

    def loss_context(self) -> dict[str, Any]:
        """Supply values for arguments accepted by the configured loss constructors.

        For a new required argument such as ``class_names``, return its value here
        and call ``catalog.registry(Category.LOSSES).add_injected_params("class_names")``
        so configuration validation can defer that argument until assembly.
        """
        context: dict[str, Any] = {}
        if self.target_info.ignore_index is not None:
            context["ignore_index"] = self.target_info.ignore_index
        if self.target_info.num_classes is not None:
            context["num_classes"] = self.target_info.num_classes
        return context

    def set_loss(self, loss: nn.Module | None = None) -> None:
        """Validate and install a loss before optimizer setup. Omit it to select the task default."""
        if loss is None:
            loss = self.default_loss()
        if not isinstance(loss, nn.Module):
            raise ConfigError(f"{self.context}: loss must be a torch.nn.Module, got {type(loss).__name__}.")
        self._validate_loss(loss)
        self.loss = loss

    def require_loss(self) -> nn.Module:
        """Return the configured loss or report an incomplete training setup."""
        loss = self.loss
        if loss is None:
            raise ConfigError(f"{self.context} requires set_loss() before training or compute().")
        return loss

    @abstractmethod
    def compute(self, model_output: ModelOutput, batch: Batch, stage: Stage) -> TaskResult:
        """Compute this task's unweighted loss and optional per-step scalar metrics."""

    @abstractmethod
    def predict(self, output: Tensor) -> Tensor:
        """Convert raw head outputs into user-facing predictions (probabilities, values, or embeddings)."""

    def validate_metric_view(self, view: str | None) -> None:
        """Reject any named metric view not declared in ``metric_views``."""
        if view is None or view in self.metric_views:
            return
        if not self.metric_views:
            raise ConfigError(f"{self.context} declares no named metric views. Got view={view!r}.")
        raise ConfigError(f"{self.context} has no metric view {view!r}. Available views: {list(self.metric_views)}.")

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
        validate_supervised_loss(loss, context=self.context)

    def _require_output(self, model_output: ModelOutput) -> Tensor:
        output = model_output.outputs.get(self.name)
        if not isinstance(output, Tensor):
            raise ModelError(f"{self.context}: missing model output tensor.")
        return output

    def _require_target(self, batch: Batch) -> Tensor:
        target = batch.targets.get(self.name)
        if not isinstance(target, Tensor):
            raise DataError(f"{self.context}: missing target tensor in batch.")
        return target

    def _evaluate_loss(self, *inputs: Tensor | None) -> TaskResult:
        loss = self.require_loss()
        if isinstance(loss, CompositeLoss):
            output, target = inputs
            assert isinstance(output, Tensor) and isinstance(target, Tensor)
            total, components = loss.forward_with_components(output, target)
            return TaskResult(loss=total, metrics=dict(components))
        value = loss(*inputs)
        if not isinstance(value, Tensor) or value.ndim != 0:
            actual = f"shape {tuple(value.shape)}" if isinstance(value, Tensor) else type(value).__name__
            raise ModelError(
                f"{self.context} loss ({type(loss).__name__}) must return a scalar (0D) tensor, got {actual}.",
            )
        return TaskResult(loss=value)
