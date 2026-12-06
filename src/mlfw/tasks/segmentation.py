"""Semantic segmentation over dense class-index targets."""

from typing import Any

from torch import nn

from mlfw.core import Batch, ConfigError, Geometry, Layout, ModelError, ModelOutput, Stage, TargetInfo, TensorInfo
from mlfw.tasks.base import Objective, ObjectiveResult
from mlfw.tasks.registry import task_registry


@task_registry.register("segmentation")
class SegmentationObjective(Objective):
    """Supervise spatial logits at the resolution of the encoded mask."""

    def __init__(self, name: str, target_info: TargetInfo, weight: float = 1.0, loss: nn.Module | None = None) -> None:
        super().__init__(name=name, weight=weight)
        if loss is None:
            loss = (
                nn.CrossEntropyLoss()
                if target_info.ignore_index is None
                else nn.CrossEntropyLoss(ignore_index=target_info.ignore_index)
            )
        self.loss = loss

    def prediction_info(self, target: TargetInfo) -> TensorInfo:
        if target.geometry is not Geometry.MASK:
            raise ConfigError(f"Segmentation objective '{self.name}' requires a mask target.")
        if target.num_classes is None:
            raise ConfigError(f"Segmentation objective '{self.name}' requires TargetInfo.num_classes.")
        return TensorInfo(Layout.SPATIAL, target.num_classes)

    def metric_context(self, target: TargetInfo) -> dict[str, Any]:
        return {"num_classes": target.num_classes, "ignore_index": target.ignore_index}

    def compute(self, model_output: ModelOutput, batch: Batch, stage: Stage) -> ObjectiveResult:
        logits = model_output.outputs[self.name]
        mask = batch.targets[self.name]
        if logits.ndim != 4 or mask.ndim != 3 or logits.shape[0] != mask.shape[0] or logits.shape[2:] != mask.shape[1:]:
            raise ModelError(
                f"Segmentation objective '{self.name}' requires logits (B,C,H,W) and a mask (B,H,W) "
                f"with matching batch size and resolution. Got {tuple(logits.shape)} and {tuple(mask.shape)}."
            )
        return ObjectiveResult(loss=self.loss(logits, mask))
