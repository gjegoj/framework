"""Regression tests ensuring hot-path losses and segmentation tasks avoid host-device sync ops."""

from __future__ import annotations

import pytest
import torch
from torch import Tensor, nn
from torch.profiler import ProfilerActivity, profile

from mlfw.core import Batch, Geometry, ModelOutput, Stage, TargetInfo
from mlfw.losses import (
    ArcFaceLoss,
    BinaryCrossEntropyLoss,
    CosineArcFaceLoss,
    CrossEntropyLoss,
    FocalLoss,
)
from mlfw.tasks import BinarySegmentationTask, SegmentationTask

_SYNC_OPS = frozenset(
    {
        "aten::item",
        "aten::is_nonzero",
        "aten::nonzero",
        "aten::masked_select",
        "aten::_local_scalar_dense",
    }
)


def _assert_no_sync(loss_fn: nn.Module, logits: Tensor, targets: Tensor) -> None:
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        loss = loss_fn(logits, targets)
        loss.backward()
    ops = {event.key for event in prof.key_averages()}
    assert not ops.intersection(_SYNC_OPS), f"Unexpected host-device sync ops: {sorted(ops.intersection(_SYNC_OPS))}"


@pytest.mark.parametrize(
    ("loss_fn", "logits_shape", "targets"),
    [
        (CrossEntropyLoss(ignore_index=-100), (4, 3), torch.tensor([0, 1, 2, -100])),
        (
            CrossEntropyLoss(weight=torch.tensor([0.5, 1.5, 2.0]), ignore_index=-100, label_smoothing=0.1),
            (4, 3),
            torch.tensor([0, 1, 2, -100]),
        ),
        (
            CrossEntropyLoss(ignore_index=-100, label_smoothing=0.1),
            (4, 3),
            torch.tensor([[0.7, 0.3, 0.0], [0.0, 0.0, 0.0], [0.1, 0.9, 0.0], [0.2, 0.8, 0.0]]),
        ),
        (BinaryCrossEntropyLoss(ignore_index=255), (4, 1), torch.tensor([0, 1, 255, 1])),
        (
            BinaryCrossEntropyLoss(ignore_index=255),
            (4, 1),
            torch.tensor([[0.2, 0.8], [0.0, 0.0], [0.6, 0.4], [0.5, 0.5]]),
        ),
        (FocalLoss(ignore_index=-100), (4, 3), torch.tensor([0, 1, 2, -100])),
        (
            FocalLoss(ignore_index=-100),
            (4, 3),
            torch.tensor([[0.7, 0.3, 0.0], [0.0, 0.0, 0.0], [0.1, 0.9, 0.0], [0.2, 0.8, 0.0]]),
        ),
        (FocalLoss(mode="binary", ignore_index=255), (4, 1), torch.tensor([0, 1, 255, 1])),
        (
            FocalLoss(mode="binary", ignore_index=255),
            (4, 1),
            torch.tensor([[0.2, 0.8], [0.0, 0.0], [0.6, 0.4], [0.5, 0.5]]),
        ),
        (ArcFaceLoss(num_classes=4, embedding_dim=8, ignore_index=255), (4, 8), torch.tensor([0, 1, 2, 255])),
        (CosineArcFaceLoss(ignore_index=255), (4, 3), torch.tensor([0, 1, 2, 255])),
    ],
    ids=[
        "ce_hard",
        "ce_hard_weighted_smooth",
        "ce_soft_smooth",
        "bce_hard_ignore",
        "bce_soft",
        "focal_multiclass_hard",
        "focal_multiclass_soft",
        "focal_binary_hard",
        "focal_binary_soft",
        "arcface_ignore",
        "cosine_arcface_ignore",
    ],
)
def test_losses_perform_no_host_device_syncs(
    loss_fn: nn.Module, logits_shape: tuple[int, ...], targets: Tensor
) -> None:
    _assert_no_sync(loss_fn, torch.randn(*logits_shape, requires_grad=True), targets)


@pytest.mark.parametrize("binary", [False, True], ids=["multiclass", "binary"])
def test_segmentation_tasks_perform_no_host_device_syncs_with_default_loss(binary: bool) -> None:
    info = TargetInfo("mask", geometry=Geometry.MASK, classes=("bg", "fg"), ignore_index=255)
    task = BinarySegmentationTask(info) if binary else SegmentationTask(info)
    task.set_loss()
    logits = torch.randn(2, 1 if binary else 2, 4, 4, requires_grad=True)
    mask = torch.full((2, 4, 4), 255, dtype=torch.long)
    mask[0, 0, 0] = 1
    batch = Batch({}, size=2, targets={"mask": mask})

    with profile(activities=[ProfilerActivity.CPU]) as prof:
        result = task.compute_loss(ModelOutput({"mask": logits}), batch, Stage.TRAIN)
        result.loss.backward()
    ops = {event.key for event in prof.key_averages()}
    assert not ops.intersection(_SYNC_OPS), f"Unexpected host-device sync ops: {sorted(ops.intersection(_SYNC_OPS))}"
