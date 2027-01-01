"""Semantic segmentation task contracts."""

import lightning
import pytest
import torch
from segmentation_models_pytorch.losses import DiceLoss, JaccardLoss, TverskyLoss
from torch import nn
from torchmetrics.classification import BinaryJaccardIndex

from mlfw.core import (
    CATALOG,
    Batch,
    ConfigError,
    DataError,
    Geometry,
    Layout,
    ModelError,
    ModelOutput,
    Stage,
    TargetInfo,
    TensorInfo,
)
from mlfw.losses import BinaryCrossEntropyLoss, CompositeLoss, CrossEntropyLoss, handles_all_ignored
from mlfw.tasks import BinarySegmentationTask, SegmentationTask
from mlfw.training import TrainingModule


def test_mask_metadata_drives_prediction_loss_and_metrics() -> None:
    target = TargetInfo(name="mask", geometry=Geometry.MASK, classes=("bg", "fg"), ignore_index=255)
    task = SegmentationTask(target)
    task.set_loss()
    logits = torch.tensor([[[[0.0, 7.0]], [[2.0, -3.0]]]], requires_grad=True)
    mask = torch.tensor([[[1, 255]]])
    output = ModelOutput(outputs={"mask": logits})
    batch = Batch(inputs={}, size=1, targets={"mask": mask})

    assert task.output_info == TensorInfo(layout=Layout.SPATIAL, channels=2)
    assert task.loss_kwargs() == {
        "ignore_index": 255,
        "num_classes": 2,
        "mode": "multiclass",
        "leaf_classes": ["bg", "fg"],
    }
    assert task.metric_kwargs() == {"num_classes": 2, "ignore_index": 255}
    result = task.compute_loss(output, batch, Stage.TRAIN)
    torch.testing.assert_close(result.loss, nn.CrossEntropyLoss()(logits[..., :1], mask[..., :1]))
    result.loss.backward()
    assert logits.grad is not None
    assert logits.grad[..., 0].abs().sum() > 0
    assert logits.grad[..., 1].abs().sum() == 0
    assert torch.allclose(task.predict(logits), logits.softmax(dim=1))


def test_segmentation_handles_all_ignored_mask_and_composite_loss() -> None:
    target = TargetInfo(name="mask", geometry=Geometry.MASK, classes=("bg", "a", "b"), ignore_index=255)
    task = SegmentationTask(target)
    logits = torch.randn(2, 3, 4, 4, requires_grad=True)
    all_ignored = torch.full((2, 4, 4), 255, dtype=torch.long)

    with pytest.raises(ConfigError, match=r"mask.*set_loss"):
        task.compute_loss(
            ModelOutput(outputs={"mask": logits}), Batch(inputs={}, size=2, targets={"mask": all_ignored}), Stage.TRAIN
        )
    task.set_loss()
    zero_res = task.compute_loss(
        ModelOutput(outputs={"mask": logits}), Batch(inputs={}, size=2, targets={"mask": all_ignored}), Stage.TRAIN
    )
    assert torch.isfinite(zero_res.loss)
    assert zero_res.loss.item() == 0.0
    zero_res.loss.backward()

    task.set_loss(
        CompositeLoss(
            losses={"ce": nn.CrossEntropyLoss(ignore_index=255), "dice": DiceLoss(mode="multiclass", ignore_index=255)},
            weights={"ce": 0.5, "dice": 0.5},
        ),
    )
    mask = torch.randint(0, 3, (2, 4, 4))
    comp_res = task.compute_loss(
        ModelOutput(outputs={"mask": logits}), Batch(inputs={}, size=2, targets={"mask": mask}), Stage.TRAIN
    )
    assert set(comp_res.logs) == {"loss_ce", "loss_dice"}
    assert torch.isfinite(comp_res.loss)

    # External/composite losses (raw nn.CrossEntropyLoss returns NaN on all-ignored masks) keep zero_loss guard.
    ext_logits = logits.detach().clone().requires_grad_(True)
    ext_zero = task.compute_loss(
        ModelOutput(outputs={"mask": ext_logits}), Batch(inputs={}, size=2, targets={"mask": all_ignored}), Stage.TRAIN
    )
    assert ext_zero.loss.item() == 0.0
    ext_zero.loss.backward()
    assert ext_logits.grad is not None and torch.isfinite(ext_logits.grad).all()
    assert torch.equal(ext_logits.grad, torch.zeros_like(ext_logits))


@pytest.mark.parametrize(
    ("target", "error"),
    [
        (TargetInfo(name="mask", classes=("bg", "fg")), "mask"),
        (TargetInfo(name="mask", geometry=Geometry.MASK), "at least 2 classes"),
    ],
)
def test_segmentation_requires_mask_and_class_count(target: TargetInfo, error: str) -> None:
    with pytest.raises(ConfigError, match=error):
        SegmentationTask(target)


@pytest.mark.parametrize("mask", [torch.zeros(2, 2, 2), torch.full((2, 2, 2), 255.0), torch.zeros(2, 1, 2, 2)])
@pytest.mark.parametrize("channels", [1, 2])
def test_segmentation_requires_integer_mask_planes_even_when_all_ignored(mask: torch.Tensor, channels: int) -> None:
    info = TargetInfo("mask", classes=("bg", "fg"), geometry=Geometry.MASK, ignore_index=255)
    task = BinarySegmentationTask(info) if channels == 1 else SegmentationTask(info)
    task.set_loss()
    batch = Batch({}, size=2, targets={"mask": mask})
    for evaluate in (task.compute_loss, task.metric_inputs):
        with pytest.raises(DataError, match=r"mask.*integer.*\(B, H, W\)"):
            evaluate(ModelOutput({"mask": torch.zeros(2, channels, 2, 2)}), batch, Stage.VAL)


def test_segmentation_rejects_mismatched_logits_and_target_resolution() -> None:
    target = TargetInfo(name="mask", geometry=Geometry.MASK, classes=("bg", "fg"))
    task = SegmentationTask(target)
    task.set_loss()
    batch = Batch({}, size=1, targets={"mask": torch.zeros(1, 8, 8, dtype=torch.long)})
    for evaluate in (task.compute_loss, task.metric_inputs):
        with pytest.raises(ModelError, match=r"mask.*resolution"):
            evaluate(ModelOutput({"mask": torch.zeros(1, 2, 4, 4)}), batch, Stage.TRAIN)


def test_segmentation_rejects_extra_channels_even_when_every_pixel_is_ignored() -> None:
    task = SegmentationTask(TargetInfo("mask", geometry=Geometry.MASK, classes=("bg", "fg"), ignore_index=255))
    task.set_loss()
    batch = Batch(inputs={}, size=1, targets={"mask": torch.full((1, 2, 2), 255)})
    for evaluate in (task.compute_loss, task.metric_inputs):
        with pytest.raises(ModelError, match=r"mask.*\(B, 2, H, W\).*\(1, 3, 2, 2\)"):
            evaluate(ModelOutput(outputs={"mask": torch.zeros(1, 3, 2, 2)}), batch, Stage.TRAIN)


def test_binary_segmentation_task_contracts_composite_and_torchmetrics() -> None:
    target = TargetInfo(name="fg", geometry=Geometry.MASK, classes=("bg", "fg"), ignore_index=255)
    task = BinarySegmentationTask(target)
    task.set_loss()

    assert CATALOG.registry("tasks").get("binary_segmentation") is BinarySegmentationTask
    assert task.output_info == TensorInfo(layout=Layout.SPATIAL, channels=1)
    assert task.loss_kwargs() == {"ignore_index": 255, "num_classes": 2, "mode": "binary"}
    assert task.metric_kwargs() == {"ignore_index": 255}

    logits = torch.tensor([[[[3.0, -3.0], [3.0, 5.0]]]], requires_grad=True)
    mask = torch.tensor([[[1, 0], [1, 255]]])
    batch = Batch(inputs={}, size=1, targets={"fg": mask})
    output = ModelOutput(outputs={"fg": logits})

    res = task.compute_loss(output, batch, Stage.TRAIN)
    assert torch.isfinite(res.loss)
    res.loss.backward()
    assert logits.grad is not None
    assert logits.grad[0, 0, 1, 1].item() == 0.0

    # Composite BCE + SMP DiceLoss(mode="binary") with ignore_index=255.
    task.set_loss(
        CompositeLoss(
            losses={"bce": BinaryCrossEntropyLoss(ignore_index=255), "dice": DiceLoss(mode="binary", ignore_index=255)},
            weights={"bce": 0.5, "dice": 0.5},
        ),
    )
    comp = task.compute_loss(output, batch, Stage.TRAIN)
    assert set(comp.logs) == {"loss_bce", "loss_dice"}

    # Real BinaryJaccardIndex metric updates cleanly from metric_inputs.
    iou = BinaryJaccardIndex(**task.metric_kwargs())
    pair = task.metric_inputs(output, batch, Stage.VAL)
    assert pair is not None
    iou.update(pair.preds, pair.target)
    assert iou.compute().item() == 1.0
    assert torch.allclose(task.predict(logits), logits.sigmoid())

    # All-ignored mask returns 0 without NaN.
    zero_res = task.compute_loss(
        output, Batch(inputs={}, size=1, targets={"fg": torch.full((1, 2, 2), 255)}), Stage.TRAIN
    )
    assert torch.isfinite(zero_res.loss)
    assert zero_res.loss.item() == 0.0

    # Logits inside [0, 1] (0.2, 0.3 -> sigmoid > 0.5) must still classify as foreground (IoU == 1.0).
    small_logits = torch.full((1, 1, 2, 2), 0.25)
    small_pair = task.metric_inputs(
        ModelOutput(outputs={"fg": small_logits}),
        Batch(inputs={}, size=1, targets={"fg": torch.ones(1, 2, 2, dtype=torch.long)}),
        Stage.VAL,
    )
    assert small_pair is not None
    small_iou = BinaryJaccardIndex(**task.metric_kwargs())
    small_iou.update(small_pair.preds, small_pair.target)
    assert small_iou.compute().item() == 1.0

    with pytest.raises(ConfigError, match="_target_: bce"):
        BinarySegmentationTask(target).set_loss(nn.BCEWithLogitsLoss())
    with pytest.raises(ConfigError, match="exactly 2 classes"):
        BinarySegmentationTask(
            TargetInfo(name="fg", geometry=Geometry.MASK, classes=("bg", "a", "b")),
        )
    with pytest.raises(ModelError, match=r"\(B, 1, H, W\)"):
        task.compute_loss(ModelOutput(outputs={"fg": torch.zeros(1, 2, 2, 2)}), batch, Stage.TRAIN)


@pytest.mark.parametrize(
    ("binary", "loss_fn", "expected_safe", "check_partial"),
    [
        (
            False,
            CompositeLoss(
                {"ce": CrossEntropyLoss(ignore_index=255), "dice": DiceLoss(mode="multiclass", ignore_index=255)},
                {"ce": 1.0, "dice": 0.5},
            ),
            True,
            True,
        ),
        (
            True,
            CompositeLoss(
                {"bce": BinaryCrossEntropyLoss(ignore_index=255), "dice": DiceLoss(mode="binary", ignore_index=255)},
                {"bce": 1.0, "dice": 0.5},
            ),
            True,
            True,
        ),
        (False, JaccardLoss(mode="multiclass", ignore_index=255), True, True),
        (False, TverskyLoss(mode="multiclass", ignore_index=255, gamma=0.75), False, True),
        (False, DiceLoss(mode="multiclass", ignore_index=255, eps=0.0), False, False),
        (True, DiceLoss(mode="binary"), False, False),
        (
            False,
            CompositeLoss(
                {"ce": nn.CrossEntropyLoss(ignore_index=255), "dice": DiceLoss(mode="multiclass", ignore_index=255)},
                {"ce": 1.0, "dice": 0.5},
            ),
            False,
            False,
        ),
    ],
    ids=[
        "ce_dice",
        "bce_dice",
        "jaccard",
        "tversky_gamma_075",
        "dice_eps_zero",
        "dice_missing_ignore",
        "nn_ce_dice",
    ],
)
def test_segmentation_all_ignored_and_partial_mask_losses(
    binary: bool, loss_fn: nn.Module, expected_safe: bool, check_partial: bool
) -> None:
    classes = ("bg", "fg") if binary else ("bg", "a", "b")
    info = TargetInfo("mask", geometry=Geometry.MASK, classes=classes, ignore_index=255)
    task: SegmentationTask | BinarySegmentationTask = BinarySegmentationTask(info) if binary else SegmentationTask(info)
    task.set_loss(loss_fn)
    assert handles_all_ignored(loss_fn, ignore_index=255) is expected_safe

    channels = 1 if binary else 3
    all_ignored = Batch({}, size=2, targets={"mask": torch.full((2, 4, 4), 255, dtype=torch.long)})
    zero_logits = torch.randn(2, channels, 4, 4, requires_grad=True)
    zero_res = task.compute_loss(ModelOutput({"mask": zero_logits}), all_ignored, Stage.TRAIN)
    assert zero_res.loss.item() == 0.0
    zero_res.loss.backward()
    assert zero_logits.grad is not None and torch.isfinite(zero_logits.grad).all()
    assert torch.equal(zero_logits.grad, torch.zeros_like(zero_logits))

    if not check_partial:
        return
    mask = torch.full((2, 4, 4), 255, dtype=torch.long)
    mask[0, 0, 0] = 1
    mask[1, 1, 1] = 0
    partial_batch = Batch({}, size=2, targets={"mask": mask})
    l_compute = torch.randn(2, channels, 4, 4, requires_grad=True)
    l_apply = l_compute.detach().clone().requires_grad_(True)
    res_compute = task.compute_loss(ModelOutput({"mask": l_compute}), partial_batch, Stage.TRAIN)
    res_apply = task.apply_loss(l_apply, mask)
    torch.testing.assert_close(res_compute.loss, res_apply.loss)
    res_compute.loss.backward()
    res_apply.loss.backward()
    assert l_compute.grad is not None and l_apply.grad is not None
    torch.testing.assert_close(l_compute.grad, l_apply.grad)


def test_segmentation_composite_epoch_logs_include_zero_for_all_ignored_batch() -> None:
    class _ZeroModel(nn.Module):
        def forward(self, inputs: dict[str, torch.Tensor]) -> ModelOutput:
            batch_size = inputs["x"].shape[0]
            return ModelOutput({"mask": torch.zeros(batch_size, 3, 2, 2)})

    info = TargetInfo("mask", geometry=Geometry.MASK, classes=("bg", "a", "b"), ignore_index=255)
    task = SegmentationTask(info)
    task.set_loss(
        CompositeLoss(
            {"ce": CrossEntropyLoss(ignore_index=255), "dice": DiceLoss(mode="multiclass", ignore_index=255)},
            {"ce": 1.0, "dice": 0.5},
        )
    )
    module = TrainingModule(model=_ZeroModel(), tasks={"mask": task})
    batches = [
        Batch({"x": torch.zeros(2, 1)}, size=2, targets={"mask": torch.ones(2, 2, 2, dtype=torch.long)}),
        Batch({"x": torch.zeros(2, 1)}, size=2, targets={"mask": torch.full((2, 2, 2), 255, dtype=torch.long)}),
    ]
    trainer = lightning.Trainer(
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.validate(module, dataloaders=iter(batches), verbose=False)
    metrics = trainer.callback_metrics
    expected_ce = float(torch.log(torch.tensor(3.0))) / 2.0
    expected_dice = (1.0 / 6.0) / 2.0
    assert metrics["val/mask/loss_ce"].item() == pytest.approx(expected_ce, abs=1e-5)
    assert metrics["val/mask/loss_dice"].item() == pytest.approx(expected_dice, abs=1e-5)
    assert metrics["val/mask/loss"].item() == pytest.approx(expected_ce + 0.5 * expected_dice, abs=1e-5)


def test_handles_all_ignored_skips_attribute_checks_for_unknown_loss() -> None:
    class _TensorIgnoreLoss(nn.Module):
        ignore_index: torch.Tensor

        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("ignore_index", torch.tensor([0, 255]))

        def forward(self, logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            valid = ~torch.isin(mask, self.ignore_index)
            return logits.mean(dim=1)[valid].square().mean()

    custom_loss = _TensorIgnoreLoss()
    assert handles_all_ignored(custom_loss, ignore_index=255) is False

    info = TargetInfo("mask", geometry=Geometry.MASK, classes=("bg", "a", "b"), ignore_index=255)
    task = SegmentationTask(info)
    task.set_loss(custom_loss)

    logits = torch.randn(2, 3, 2, 2, requires_grad=True)
    all_ignored = Batch({}, size=2, targets={"mask": torch.full((2, 2, 2), 255, dtype=torch.long)})
    zero_res = task.compute_loss(ModelOutput({"mask": logits}), all_ignored, Stage.TRAIN)
    assert zero_res.loss.item() == 0.0

    partial_mask = torch.full((2, 2, 2), 255, dtype=torch.long)
    partial_mask[0, 0, 0] = 1
    partial_res = task.compute_loss(
        ModelOutput({"mask": logits}), Batch({}, size=2, targets={"mask": partial_mask}), Stage.TRAIN
    )
    assert torch.isfinite(partial_res.loss)
