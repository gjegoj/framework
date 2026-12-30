"""Unit tests for the EMA callback (math, delayed start, checkpointing, test, and resume)."""

from __future__ import annotations

from pathlib import Path
from typing import cast
from unittest.mock import PropertyMock, patch

import lightning
import pytest
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from torch import nn
from torch.profiler import ProfilerActivity, profile
from torch.utils.data import DataLoader, TensorDataset

from mlfw.callbacks import EMA
from mlfw.core import CheckpointWeights, ConfigError


class _ScalarModule(lightning.LightningModule):
    """Deterministic 1-parameter module: each SGD(lr=1) step increments `w` by +1.0."""

    index_table: torch.Tensor
    running_stat: torch.Tensor

    def __init__(self, init_value: float = 0.0) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.tensor([init_value]))
        self.register_buffer("index_table", torch.arange(200, dtype=torch.int64))
        self.register_buffer("running_stat", torch.tensor([0.0]))
        self.val_weights: list[float] = []
        self.test_weights: list[float] = []

    def training_step(self, batch: tuple[torch.Tensor], batch_idx: int) -> torch.Tensor:
        del batch, batch_idx
        self.running_stat.add_(1.0)
        return -self.w.sum()

    def validation_step(self, batch: tuple[torch.Tensor], batch_idx: int) -> None:
        del batch, batch_idx
        if self.trainer.sanity_checking:
            return
        self.val_weights.append(float(self.w.item()))
        self.log("val/loss", float(self.w.item()), on_step=False, on_epoch=True)

    def test_step(self, batch: tuple[torch.Tensor], batch_idx: int) -> None:
        del batch, batch_idx
        self.test_weights.append(float(self.w.item()))

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.SGD(self.parameters(), lr=1.0)


def _loader(steps: int) -> DataLoader[tuple[torch.Tensor, ...]]:
    return DataLoader(TensorDataset(torch.zeros(steps, 1)), batch_size=1, shuffle=False)


def test_ema_validates_constructor_arguments() -> None:
    cb = EMA(decay=0.99, after=2, update_every_n_steps=4, use_buffers=False, device="cpu")
    assert isinstance(cb, CheckpointWeights)
    assert cb.decay == 0.99
    assert cb.after == 2
    assert cb.update_every_n_steps == 4

    for bad_decay in (0.0, 1.0, -0.5, 1.2, float("nan"), float("inf"), True, "0.9"):
        with pytest.raises(ConfigError, match=r"EMA\.decay"):
            EMA(decay=bad_decay)  # type: ignore[arg-type]

    for bad_after in (0, -1, 0.0, 1.0, 1.5, float("nan"), True, False, "2"):
        with pytest.raises(ConfigError, match=r"EMA\.after"):
            EMA(after=bad_after)  # type: ignore[arg-type]

    for bad_steps in (0, -1, True, 1.5):
        with pytest.raises(ConfigError, match=r"EMA\.update_every_n_steps"):
            EMA(update_every_n_steps=bad_steps)  # type: ignore[arg-type]

    with pytest.raises(ConfigError, match=r"EMA\.use_buffers"):
        EMA(use_buffers="yes")  # type: ignore[arg-type]

    for bad_device in ("", "  ", "nonexistent_device_xyz", 123):
        with pytest.raises(ConfigError, match=r"EMA\.device"):
            EMA(device=bad_device)  # type: ignore[arg-type]


def test_ema_preserves_integer_buffers_while_averaging_floating_buffers() -> None:
    module = _ScalarModule(init_value=0.0)
    expected_indices = module.index_table.clone()
    ema = EMA(decay=0.9999, use_buffers=True)
    trainer = lightning.Trainer(
        max_epochs=1,
        accelerator="cpu",
        callbacks=[ema],
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(module, train_dataloaders=_loader(3), val_dataloaders=_loader(1))

    assert torch.equal(module.index_table, expected_indices)
    # Floating buffer averages across steps 1, 2, 3 instead of staying raw (3.0).
    assert module.running_stat.item() < 2.0


@pytest.mark.parametrize("accumulate_grad_batches", [1, 2])
def test_ema_delays_updates_until_after_epoch_without_double_or_stale_updates(
    accumulate_grad_batches: int,
) -> None:
    # 2 epochs x 2 optimizer steps/epoch -> raw w after optimizer steps 1, 2, 3, 4 is 1, 2, 3, 4.
    # With after=1 and decay=0.5:
    #   Epoch 0 (steps 1, 2): no EMA update -> val sees live weight 2.0.
    #   Epoch 1: step 3 initializes EMA=3.0 (n=1), step 4 updates EMA=0.5*3.0 + 0.5*4.0 = 3.5 (n=2).
    #   Under gradient accumulation, microbatch 0 of epoch 1 has global_step=2 and must NOT trigger EMA.
    module = _ScalarModule(init_value=0.0)
    ema = EMA(decay=0.5, after=1)
    trainer = lightning.Trainer(
        max_epochs=2,
        accelerator="cpu",
        accumulate_grad_batches=accumulate_grad_batches,
        callbacks=[ema],
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(module, train_dataloaders=_loader(2 * accumulate_grad_batches), val_dataloaders=_loader(1))

    assert ema._average_model is not None
    assert int(ema._average_model.n_averaged.item()) == 2
    assert module.val_weights == [2.0, 3.5]
    assert module.w.item() == pytest.approx(3.5)


def test_ema_keeps_trained_weights_when_fit_ends_before_after_epoch(tmp_path: Path) -> None:
    module = _ScalarModule(init_value=0.0)
    ema = EMA(decay=0.5, after=5)
    ckpt = ModelCheckpoint(dirpath=tmp_path, filename="best", monitor="val/loss", mode="max")
    trainer = lightning.Trainer(
        max_epochs=2,
        accelerator="cpu",
        callbacks=[ema, ckpt],
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(module, train_dataloaders=_loader(2), val_dataloaders=_loader(1))

    assert module.val_weights == [2.0, 4.0]
    assert module.w.item() == pytest.approx(4.0)
    assert ema.checkpoint_state_dict() is None
    saved = torch.load(ckpt.best_model_path, map_location="cpu", weights_only=False)
    assert "current_model_state" not in saved
    assert saved["state_dict"]["w"].item() == pytest.approx(4.0)


def test_ema_standalone_validate_and_test_with_best_checkpoint_evaluate_saved_ema(tmp_path: Path) -> None:
    # Epoch 0: EMA=1.5 (best under mode="min"); Epoch 1: EMA=3.125 (in-memory final average).
    # Standalone trainer.validate(ckpt_path="best") and trainer.test(ckpt_path="best") on the SAME
    # trainer must both evaluate saved best EMA (1.5), never raw weights (2.0) or final average (3.125).
    module = _ScalarModule(init_value=0.0)
    ema = EMA(decay=0.5)
    ckpt = ModelCheckpoint(dirpath=tmp_path, filename="best", monitor="val/loss", mode="min")
    trainer = lightning.Trainer(
        max_epochs=2,
        accelerator="cpu",
        callbacks=[ema, ckpt],
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(module, train_dataloaders=_loader(2), val_dataloaders=_loader(1))

    saved = torch.load(ckpt.best_model_path, map_location="cpu", weights_only=False)
    assert saved["state_dict"]["w"].item() == pytest.approx(1.5)
    assert saved["current_model_state"]["w"].item() == pytest.approx(2.0)

    module.val_weights.clear()
    trainer.validate(module, dataloaders=_loader(1), ckpt_path="best", verbose=False)
    assert module.val_weights == [pytest.approx(1.5)]

    trainer.test(module, dataloaders=_loader(1), ckpt_path="best", verbose=False)
    assert module.test_weights == [pytest.approx(1.5)]


@pytest.mark.parametrize("save_top_k", [1, 0])
def test_ema_checkpoint_resume_matches_uninterrupted_run(tmp_path: Path, save_top_k: int) -> None:
    # Uninterrupted 2-epoch run (2 steps/epoch):
    #   step 1: w=1, EMA=1.0; step 2: w=2, EMA=1.5; step 3: w=3, EMA=2.25; step 4: w=4, EMA=3.125.
    # Covers both ordinary epoch save (save_top_k=1) and on_train_end save (save_top_k=0, save_last=True).
    uninterrupted = _ScalarModule(init_value=0.0)
    trainer_full = lightning.Trainer(
        max_epochs=2,
        accelerator="cpu",
        callbacks=[EMA(decay=0.5)],
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer_full.fit(uninterrupted, train_dataloaders=_loader(2), val_dataloaders=_loader(1))
    assert uninterrupted.w.item() == pytest.approx(3.125)

    part1 = _ScalarModule(init_value=0.0)
    ckpt = ModelCheckpoint(dirpath=tmp_path / f"k{save_top_k}", filename="ep0", save_top_k=save_top_k, save_last=True)
    trainer_p1 = lightning.Trainer(
        max_epochs=1,
        accelerator="cpu",
        callbacks=[EMA(decay=0.5), ckpt],
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer_p1.fit(part1, train_dataloaders=_loader(2), val_dataloaders=_loader(1))
    saved_last = torch.load(ckpt.last_model_path, map_location="cpu", weights_only=False)
    assert saved_last["state_dict"]["w"].item() == pytest.approx(1.5)
    assert saved_last["current_model_state"]["w"].item() == pytest.approx(2.0)

    part2 = _ScalarModule(init_value=0.0)
    trainer_p2 = lightning.Trainer(
        max_epochs=2,
        accelerator="cpu",
        callbacks=[EMA(decay=0.5)],
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer_p2.fit(part2, train_dataloaders=_loader(2), val_dataloaders=_loader(1), ckpt_path=ckpt.last_model_path)
    assert part2.w.item() == pytest.approx(uninterrupted.w.item())
    assert part2.val_weights == [pytest.approx(uninterrupted.val_weights[-1])]


@pytest.mark.parametrize("use_buffers", [True, False])
def test_ema_foreach_update_math_buffers_channels_last_and_no_sync(use_buffers: bool) -> None:
    class _ConvBnModule(lightning.LightningModule):
        clamp_bounds: torch.Tensor

        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 4, 3)
            self.conv.weight.data = self.conv.weight.data.to(memory_format=torch.channels_last)
            self.bn = nn.BatchNorm2d(4)
            self.register_buffer("clamp_bounds", torch.tensor([-torch.inf, torch.inf]))

        def set_values(self, value: float, count: int) -> None:
            with torch.no_grad():
                self.conv.weight.fill_(value)
                assert self.conv.bias is not None
                self.conv.bias.fill_(value)
                assert self.bn.running_mean is not None and self.bn.num_batches_tracked is not None
                self.bn.running_mean.fill_(value)
                self.bn.num_batches_tracked.fill_(count)

    module = _ConvBnModule()
    ema = EMA(decay=0.75, use_buffers=use_buffers)
    trainer = lightning.Trainer(
        max_epochs=1,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    ema.setup(trainer, module, "fit")
    ema.on_fit_start(trainer, module)
    assert ema._average_model is not None
    avg_module = cast(_ConvBnModule, ema._average_model.module)
    assert module.bn.running_mean is not None
    assert avg_module.bn.running_mean is not None
    assert avg_module.bn.num_batches_tracked is not None

    # Step 1 (value=3.0, count=3): initializes EMA copy exactly.
    module.set_values(3.0, 3)
    with patch.object(lightning.Trainer, "global_step", new_callable=PropertyMock, return_value=1):
        ema.on_train_batch_end(trainer, module, None, None, 0)
    assert torch.allclose(avg_module.conv.weight, torch.full_like(module.conv.weight, 3.0))
    assert int(avg_module.bn.num_batches_tracked.item()) == 3

    # Step 2 (value=5.0, count=5): 0.75 * 3.0 + 0.25 * 5.0 = 3.5.
    module.set_values(5.0, 5)
    with (
        patch.object(lightning.Trainer, "global_step", new_callable=PropertyMock, return_value=2),
        profile(activities=[ProfilerActivity.CPU]) as prof,
    ):
        ema.on_train_batch_end(trainer, module, None, None, 1)

    ops = {event.key for event in prof.key_averages()}
    sync_ops = {"aten::item", "aten::is_nonzero", "aten::nonzero", "aten::masked_select", "aten::_local_scalar_dense"}
    assert not ops.intersection(sync_ops), f"Unexpected sync ops: {sorted(ops.intersection(sync_ops))}"
    assert {"aten::_foreach_mul_", "aten::_foreach_add_", "aten::_foreach_copy_"} <= ops

    expected_mean = 3.5 if use_buffers else 5.0
    assert torch.allclose(avg_module.conv.weight, torch.full_like(module.conv.weight, 3.5))
    assert torch.allclose(avg_module.bn.running_mean, torch.full_like(module.bn.running_mean, expected_mean))
    assert int(avg_module.bn.num_batches_tracked.item()) == 5
    assert torch.equal(avg_module.clamp_bounds, torch.tensor([-torch.inf, torch.inf]))
    assert avg_module.conv.weight.is_contiguous(memory_format=torch.channels_last)
