"""Framework-owned objective extension point."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from torch import Tensor, nn

from mlfw.core import Batch, ModelOutput, Stage, TargetInfo, TensorInfo


@dataclass(frozen=True, slots=True)
class ObjectiveResult:
    """Output of one objective evaluation."""

    loss: Tensor
    metrics: dict[str, float] = field(default_factory=dict)


class Objective(nn.Module, ABC):
    """A named, weighted objective with its own trainable components and build/metric hooks."""

    def __init__(self, name: str, weight: float = 1.0) -> None:
        super().__init__()
        self.name = name
        self.weight = weight

    def metric_context(self, target: TargetInfo) -> dict[str, Any]:
        """Extra keyword arguments injected into TorchMetrics constructors for this objective."""
        del target
        return {}

    def metric_inputs(self, model_output: ModelOutput, batch: Batch) -> tuple[Tensor, Tensor] | None:
        """Return `(predictions, targets)` for metric updates, or None if not applicable."""
        if self.name not in model_output.outputs or self.name not in batch.targets:
            return None
        return model_output.outputs[self.name], batch.targets[self.name]

    @abstractmethod
    def prediction_info(self, target: TargetInfo) -> TensorInfo:
        """Derive the required prediction layout and width from target metadata."""

    @abstractmethod
    def compute(self, model_output: ModelOutput, batch: Batch, stage: Stage) -> ObjectiveResult:
        """Compute this objective's unweighted loss using predictions or named activations."""
