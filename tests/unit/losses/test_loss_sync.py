"""Regression tests ensuring hot-path losses and segmentation tasks avoid host-device sync ops."""

from __future__ import annotations

import pytest
import torch
from segmentation_models_pytorch.losses import DiceLoss, JaccardLoss
from torch import Tensor, nn
from torch.profiler import ProfilerActivity, profile

from mlfw.core import Batch, Geometry, ModelOutput, Stage, TargetInfo
from mlfw.losses import (
    ArcFaceLoss,
    BinaryCrossEntropyLoss,
    CompositeLoss,
    CosineArcFaceLoss,
    CrossEntropyLoss,
    FocalLoss,
    HierarchicalLoss,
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
        (
            HierarchicalLoss(
                hierarchy={"food": {"yogurt": ["a", "b"]}, "drinks": ["c"]},
                leaf_classes=("a", "b", "c"),
                ignore_index=255,
                levels=[{"group": CrossEntropyLoss()}, {"cat": CrossEntropyLoss()}, {"leaf": FocalLoss(gamma=2.0)}],
                weights={"group": 0.2, "cat": 0.5},
            ),
            (4, 3),
            torch.tensor([0, 1, 2, 255]),
        ),
        (
            HierarchicalLoss(
                hierarchy={"food": {"yogurt": ["a", "b"]}, "drinks": ["c"]},
                leaf_classes=("a", "b", "c"),
                ignore_index=255,
                levels=[{"group": CrossEntropyLoss()}, {"cat": CrossEntropyLoss()}, {"leaf": FocalLoss(gamma=2.0)}],
                weights={"group": 0.2, "cat": 0.5},
            ),
            (4, 3),
            torch.tensor([[0.7, 0.3, 0.0], [0.0, 0.0, 0.0], [0.1, 0.9, 0.0], [0.2, 0.0, 0.8]]),
        ),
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
        "hierarchical_hard",
        "hierarchical_soft",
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


def _count_sync_ops(fn: object, *args: Tensor) -> dict[str, int]:
    assert callable(fn)
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        loss = fn(*args)
        loss.backward()
    return {event.key: int(event.count) for event in prof.key_averages() if event.key in _SYNC_OPS}


@pytest.mark.parametrize(
    ("binary", "loss_fn", "expect_zero"),
    [
        (
            False,
            CompositeLoss(
                {"ce": CrossEntropyLoss(ignore_index=255), "dice": DiceLoss(mode="multiclass", ignore_index=255)},
                {"ce": 1.0, "dice": 0.5},
            ),
            False,
        ),
        (
            True,
            CompositeLoss(
                {"bce": BinaryCrossEntropyLoss(ignore_index=255), "dice": DiceLoss(mode="binary", ignore_index=255)},
                {"bce": 1.0, "dice": 0.5},
            ),
            True,
        ),
        (False, JaccardLoss(mode="multiclass", ignore_index=255), False),
        (
            False,
            HierarchicalLoss(
                hierarchy={"food": {"yogurt": ["bg", "a"]}, "drinks": ["b"]},
                leaf_classes=("bg", "a", "b"),
                ignore_index=255,
                levels=[{"group": CrossEntropyLoss()}, {"cat": CrossEntropyLoss()}, {"leaf": FocalLoss(gamma=2.0)}],
                weights={"group": 0.2, "cat": 0.5},
            ),
            True,
        ),
        (
            False,
            HierarchicalLoss(
                hierarchy={"food": {"yogurt": ["bg", "a"]}, "drinks": ["b"]},
                leaf_classes=("bg", "a", "b"),
                ignore_index=0,
                levels=[{"group": CrossEntropyLoss()}, {"cat": CrossEntropyLoss()}, {"leaf": FocalLoss(gamma=2.0)}],
                weights={"group": 0.2, "cat": 0.5},
            ),
            True,
        ),
    ],
    ids=["ce_dice", "bce_dice", "jaccard", "hierarchical_ign255", "hierarchical_ign0"],
)
def test_segmentation_safe_smp_losses_add_no_extra_syncs(binary: bool, loss_fn: nn.Module, expect_zero: bool) -> None:
    classes = ("bg", "fg") if binary else ("bg", "a", "b")
    ignore_index = getattr(loss_fn, "ignore_index", 255) if isinstance(loss_fn, HierarchicalLoss) else 255
    info = TargetInfo("mask", geometry=Geometry.MASK, classes=classes, ignore_index=ignore_index)
    task = BinarySegmentationTask(info) if binary else SegmentationTask(info)
    task.set_loss(loss_fn)
    channels = 1 if binary else 3
    mask = torch.full((2, 4, 4), ignore_index, dtype=torch.long)
    mask[0, 0, 0] = 1
    batch = Batch({}, size=2, targets={"mask": mask})

    compute_syncs = _count_sync_ops(
        lambda x: task.compute_loss(ModelOutput({"mask": x}), batch, Stage.TRAIN).loss,
        torch.randn(2, channels, 4, 4, requires_grad=True),
    )
    apply_syncs = _count_sync_ops(
        lambda x: task.apply_loss(x, mask).loss,
        torch.randn(2, channels, 4, 4, requires_grad=True),
    )
    assert compute_syncs == apply_syncs
    if expect_zero:
        assert compute_syncs == {}

    if isinstance(loss_fn, HierarchicalLoss):
        all_ign_mask = torch.full((2, 4, 4), ignore_index, dtype=torch.long)
        all_ign_batch = Batch({}, size=2, targets={"mask": all_ign_mask})
        all_ign_syncs = _count_sync_ops(
            lambda x: task.compute_loss(ModelOutput({"mask": x}), all_ign_batch, Stage.TRAIN).loss,
            torch.randn(2, channels, 4, 4, requires_grad=True),
        )
        assert all_ign_syncs == {}
