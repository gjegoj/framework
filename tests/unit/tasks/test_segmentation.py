"""Semantic segmentation objective contracts."""

import pytest
import torch
from torch import nn

from mlfw.core import Batch, ConfigError, Geometry, Layout, ModelError, ModelOutput, Stage, TargetInfo, TensorInfo
from mlfw.tasks import SegmentationObjective


def test_mask_metadata_drives_prediction_loss_and_metrics() -> None:
    target = TargetInfo(name="mask", geometry=Geometry.MASK, classes=("bg", "fg"), ignore_index=255)
    objective = SegmentationObjective(name="mask", target_info=target)
    logits = torch.tensor([[[[0.0, 7.0]], [[2.0, -3.0]]]], requires_grad=True)
    mask = torch.tensor([[[1, 255]]])
    output = ModelOutput(outputs={"mask": logits})
    batch = Batch(inputs={}, targets={"mask": mask})

    assert objective.prediction_info(target) == TensorInfo(layout=Layout.SPATIAL, channels=2)
    assert objective.metric_context(target) == {"num_classes": 2, "ignore_index": 255}
    result = objective.compute(output, batch, Stage.TRAIN)
    torch.testing.assert_close(result.loss, nn.CrossEntropyLoss()(logits[..., :1], mask[..., :1]))
    result.loss.backward()
    assert logits.grad is not None
    assert logits.grad[..., 0].abs().sum() > 0
    assert logits.grad[..., 1].abs().sum() == 0


@pytest.mark.parametrize(
    ("target", "error"),
    [
        (TargetInfo(name="mask", classes=("bg", "fg")), "mask"),
        (TargetInfo(name="mask", geometry=Geometry.MASK), "num_classes"),
    ],
)
def test_segmentation_requires_mask_and_class_count(target: TargetInfo, error: str) -> None:
    with pytest.raises(ConfigError, match=error):
        SegmentationObjective(name="mask", target_info=target).prediction_info(target)


def test_segmentation_rejects_mismatched_logits_and_target_resolution() -> None:
    target = TargetInfo(name="mask", geometry=Geometry.MASK, classes=("bg", "fg"))
    objective = SegmentationObjective(name="mask", target_info=target)
    with pytest.raises(ModelError, match=r"mask.*resolution"):
        objective.compute(
            ModelOutput(outputs={"mask": torch.zeros(1, 2, 4, 4)}),
            Batch(inputs={}, targets={"mask": torch.zeros(1, 8, 8, dtype=torch.long)}),
            Stage.TRAIN,
        )
