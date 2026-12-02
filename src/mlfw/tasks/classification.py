"""Single-label classification objective."""

from collections.abc import Mapping
from typing import Any

from torch import Tensor, nn

from mlfw.core import BackboneOutput, Batch, ConfigError, Stage, TargetInfo
from mlfw.tasks.base import Objective, ObjectiveResult
from mlfw.tasks.registry import task_registry


@task_registry.register("classification")
class ClassificationObjective(Objective):
    """Cross-entropy over the output and target named by this objective."""

    def __init__(self, name: str, weight: float = 1.0, loss: nn.Module | None = None) -> None:
        super().__init__(name=name, weight=weight)
        self.loss = loss if loss is not None else nn.CrossEntropyLoss()

    def out_features(self, target: TargetInfo) -> int:
        if target.num_classes is None:
            raise ConfigError(f"Classification objective '{self.name}' requires TargetInfo.num_classes.")
        return target.num_classes

    def metric_context(self, target: TargetInfo) -> dict[str, Any]:
        return {"num_classes": target.num_classes}

    def compute(
        self,
        model_outputs: Mapping[str, Tensor],
        batch: Batch,
        stage: Stage,
        features: BackboneOutput | None = None,
    ) -> ObjectiveResult:
        return ObjectiveResult(loss=self.loss(model_outputs[self.name], batch.targets[self.name]))
