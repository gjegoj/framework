"""Exponential Moving Average (EMA) weight averaging built on Lightning's WeightAveraging."""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from collections.abc import Iterable
from typing import Any

import lightning
import torch
from lightning.pytorch.callbacks import WeightAveraging
from lightning.pytorch.trainer.states import TrainerFn
from lightning.pytorch.utilities.types import STEP_OUTPUT
from torch import Tensor

from mlfw.callbacks._schedule import resolve_epoch_threshold, validate_epoch_threshold
from mlfw.callbacks.registry import callback_registry
from mlfw.core import ConfigError

log = logging.getLogger(__name__)


@torch.no_grad()
def _update_tensors(averaged: Iterable[Tensor], current: Iterable[Tensor], decay: float | None) -> None:
    """Update EMA tensors via foreach kernels; ``decay=None`` copies without averaging."""
    groups: dict[tuple[torch.device, torch.dtype], list[tuple[Tensor, Tensor]]] = defaultdict(list)
    for dst, src in zip(averaged, current, strict=True):
        groups[dst.device, dst.dtype].append((dst, src.to(dst)))

    for (_, dtype), pairs in groups.items():
        targets, sources = zip(*pairs, strict=True)
        if decay is None or not dtype.is_floating_point:
            torch.foreach.copy_(targets, sources)
        else:
            torch.foreach.mul_(targets, decay)
            torch.foreach.add_(targets, sources, alpha=1.0 - decay)


@callback_registry.register("ema")
class EMA(WeightAveraging):
    """Maintain an exponential moving average of model weights (`after`: epochs or fraction of `max_epochs`).

    Extends Lightning's ``WeightAveraging`` with four fixes:
      1. Integer/boolean buffers (e.g. ``relative_position_index``, ``num_batches_tracked``) copy live values
         instead of float-averaging and truncating back to integers.
      2. Validation, checkpoints, and fit end keep trained weights until the first EMA update runs; final copy
         runs in ``on_fit_end`` so ``ModelCheckpoint(save_last=True)`` preserves raw training weights.
      3. ``after`` delays EMA updates by epoch or fraction of ``max_epochs`` without double epoch-end updates or
         stale microbatch triggers under gradient accumulation.
      4. Validation swaps and checkpoint reloads restore raw weights only during ``TrainerFn.FITTING``, so
         standalone ``trainer.validate`` and ``trainer.test`` with ``ckpt_path="best"`` evaluate saved EMA weights.

    Args:
        decay (float): Exponential decay factor in ``(0, 1)``. Higher values average over a longer window.
            Defaults to ``0.999``.
        after (int | float | None): Optional delay before EMA starts updating: integer ``>= 1`` starts at that
            0-based epoch (e.g. ``2`` skips epochs 0..1), float in ``(0, 1)`` starts after that fraction of
            ``trainer.max_epochs`` (rounded up), ``None`` starts immediately on epoch 0.
        update_every_n_steps (int): Update EMA every N optimizer steps (``>= 1``). Defaults to ``1``.
        use_buffers (bool): Also average floating-point model buffers such as BatchNorm running statistics.
            Defaults to ``True``.
        device (str | None): Optional target device for the averaged copy (e.g. ``"cpu"`` to save accelerator VRAM).
    """

    def __init__(
        self,
        decay: float = 0.999,
        *,
        after: int | float | None = None,
        update_every_n_steps: int = 1,
        use_buffers: bool = True,
        device: str | None = None,
    ) -> None:
        if (
            isinstance(decay, bool)
            or not isinstance(decay, (int, float))
            or not math.isfinite(decay)
            or not 0.0 < decay < 1.0
        ):
            raise ConfigError(f"EMA.decay must be a finite float in (0, 1), got {decay!r}.")
        if (
            isinstance(update_every_n_steps, bool)
            or not isinstance(update_every_n_steps, int)
            or update_every_n_steps < 1
        ):
            raise ConfigError(
                f"EMA.update_every_n_steps must be an integer >= 1, got {update_every_n_steps!r}.",
            )
        if not isinstance(use_buffers, bool):
            raise ConfigError(f"EMA.use_buffers must be a bool, got {use_buffers!r}.")
        if device is not None:
            if not isinstance(device, str) or not device.strip():
                raise ConfigError(f"EMA.device must be a non-empty device string or None, got {device!r}.")
            try:
                torch.device(device)
            except RuntimeError as exc:
                raise ConfigError(f"EMA.device={device!r} is not a valid torch device: {exc}") from exc

        self.decay = float(decay)
        self.after = validate_epoch_threshold(after, field="EMA.after")
        self.update_every_n_steps = update_every_n_steps
        self._after_epoch: int | None = None
        self._step_at_batch_start = 0
        super().__init__(device=device, use_buffers=use_buffers)

    @property
    def _averaged(self) -> bool:
        return self._latest_update_step > 0

    def checkpoint_state_dict(self) -> dict[str, Tensor] | None:
        """Return averaged weights keyed like ``pl_module.state_dict()`` once averaging has started."""
        if not self._averaged or self._average_model is None:
            return None
        return dict(self._average_model.module.state_dict())

    def should_update(self, step_idx: int | None = None, epoch_idx: int | None = None) -> bool:
        """Update strictly on optimizer steps at ``update_every_n_steps`` cadence (never duplicated on epoch end)."""
        del epoch_idx
        return step_idx is not None and step_idx % self.update_every_n_steps == 0

    def on_fit_start(self, trainer: lightning.Trainer, pl_module: lightning.LightningModule) -> None:
        """Resolve the start epoch once against ``trainer.max_epochs`` and log the schedule."""
        del pl_module
        self._after_epoch = resolve_epoch_threshold(self.after, trainer.max_epochs, field="EMA.after")
        self._step_at_batch_start = trainer.global_step
        if self._after_epoch is None:
            log.info(
                "EMA active from epoch 0 (decay=%g, update_every_n_steps=%d).", self.decay, self.update_every_n_steps
            )
        else:
            log.info(
                "EMA active from epoch %d (decay=%g, update_every_n_steps=%d).",
                self._after_epoch,
                self.decay,
                self.update_every_n_steps,
            )

    def on_train_batch_start(
        self,
        trainer: lightning.Trainer,
        pl_module: lightning.LightningModule,
        batch: Any,
        batch_idx: int,
    ) -> None:
        """Record optimizer step before the batch so gradient accumulation never triggers a stale update."""
        del pl_module, batch, batch_idx
        self._step_at_batch_start = trainer.global_step

    def on_train_batch_end(
        self,
        trainer: lightning.Trainer,
        pl_module: lightning.LightningModule,
        outputs: STEP_OUTPUT,
        batch: Any,
        batch_idx: int,
    ) -> None:
        """Skip updates before ``after`` epoch or on microbatches where no optimizer step ran."""
        del outputs, batch, batch_idx
        if self._after_epoch is not None and trainer.current_epoch < self._after_epoch:
            return
        step = trainer.global_step
        if step <= self._step_at_batch_start or step <= self._latest_update_step:
            return
        if not self.should_update(step_idx=step - 1):
            return
        avg = self._average_model
        assert avg is not None
        decay = self.decay if self._averaged else None
        _update_tensors(avg.module.parameters(), pl_module.parameters(), decay)
        _update_tensors(avg.module.buffers(), pl_module.buffers(), decay if avg.use_buffers else None)
        avg.n_averaged.add_(1)
        self._latest_update_step = step

    def on_validation_epoch_start(self, trainer: lightning.Trainer, pl_module: lightning.LightningModule) -> None:
        """Swap EMA weights in for validation during fit only after at least one update has run."""
        if trainer.state.fn == TrainerFn.FITTING and self._averaged:
            super().on_validation_epoch_start(trainer, pl_module)

    def on_validation_epoch_end(self, trainer: lightning.Trainer, pl_module: lightning.LightningModule) -> None:
        """Restore live training weights after fit validation only when EMA weights were swapped in."""
        if trainer.state.fn == TrainerFn.FITTING and self._averaged:
            super().on_validation_epoch_end(trainer, pl_module)

    def on_save_checkpoint(
        self,
        trainer: lightning.Trainer,
        pl_module: lightning.LightningModule,
        checkpoint: dict[str, Any],
    ) -> None:
        """Save EMA weights into ``state_dict`` and raw weights into ``current_model_state`` once averaging starts."""
        if self._averaged:
            super().on_save_checkpoint(trainer, pl_module, checkpoint)

    def on_load_checkpoint(
        self,
        trainer: lightning.Trainer,
        pl_module: lightning.LightningModule,
        checkpoint: dict[str, Any],
    ) -> None:
        """Restore raw training weights only when resuming ``fit``; evaluation keeps EMA ``state_dict``."""
        if trainer.state.fn != TrainerFn.FITTING:
            return
        super().on_load_checkpoint(trainer, pl_module, checkpoint)

    def on_train_end(self, trainer: lightning.Trainer, pl_module: lightning.LightningModule) -> None:
        """Defer final EMA copy to ``on_fit_end`` so ``ModelCheckpoint.on_train_end`` saves raw weights."""
        del trainer, pl_module

    def on_fit_end(self, trainer: lightning.Trainer, pl_module: lightning.LightningModule) -> None:
        """Copy EMA weights into ``pl_module`` after all checkpoints finish saving."""
        del trainer
        if self._averaged and self._average_model is not None:
            self._copy_average_to_current(pl_module)
        else:
            log.info("EMA never updated before training ended; keeping trained weights.")
