"""Framework-owned objective extension point."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field

from torch import Tensor, nn

from mlfw.core import BackboneOutput, Batch, Stage, TargetInfo


@dataclass(frozen=True, slots=True)
class ObjectiveResult:
    """Output of one objective evaluation."""

    loss: Tensor
    metrics: dict[str, float] = field(default_factory=dict)


class Objective(nn.Module, ABC):
    """A named, weighted objective with its own trainable components."""

    def __init__(self, name: str, weight: float = 1.0) -> None:
        super().__init__()
        self.name = name
        self.weight = weight

    @abstractmethod
    def out_features(self, target: TargetInfo) -> int:
        """Derive the prediction head width from dataset metadata."""

    @abstractmethod
    def compute(
        self,
        model_outputs: Mapping[str, Tensor],
        batch: Batch,
        stage: Stage,
        features: BackboneOutput | None = None,
    ) -> ObjectiveResult:
        """Compute this objective's unweighted loss."""
