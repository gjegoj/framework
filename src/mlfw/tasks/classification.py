"""Single-label classification objective."""

from typing import Any

from torch import nn

from mlfw.core import Batch, ConfigError, Geometry, Layout, ModelOutput, Stage, TargetInfo, TensorInfo
from mlfw.tasks.base import Objective, ObjectiveResult
from mlfw.tasks.registry import task_registry


@task_registry.register("classification")
class ClassificationObjective(Objective):
    """Cross-entropy over the output and target named by this objective."""

    def __init__(self, name: str, weight: float = 1.0, loss: nn.Module | None = None) -> None:
        super().__init__(name=name, weight=weight)
        self.loss = loss if loss is not None else nn.CrossEntropyLoss()

    def prediction_info(self, target: TargetInfo) -> TensorInfo:
        if target.geometry is not Geometry.NONE:
            raise ConfigError(f"Classification objective '{self.name}' requires a global target.")
        if target.num_classes is None:
            raise ConfigError(f"Classification objective '{self.name}' requires TargetInfo.num_classes.")
        return TensorInfo(Layout.GLOBAL, target.num_classes)

    def metric_context(self, target: TargetInfo) -> dict[str, Any]:
        return {"num_classes": target.num_classes}

    def compute(self, model_output: ModelOutput, batch: Batch, stage: Stage) -> ObjectiveResult:
        return ObjectiveResult(loss=self.loss(model_output.outputs[self.name], batch.targets[self.name]))
