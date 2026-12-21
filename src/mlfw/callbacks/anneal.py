"""Schedule a scalar training parameter across epochs while keeping validation and test at base values."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping
from typing import Literal

import lightning
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.trainer.states import TrainerFn

from mlfw.callbacks._schedule import resolve_epoch_threshold, validate_epoch_threshold
from mlfw.callbacks.registry import callback_registry
from mlfw.core import ConfigError

log = logging.getLogger(__name__)

_SCHEDULES: Mapping[str, Callable[[float], float]] = {
    "linear": lambda progress: progress,
    "cosine": lambda progress: 0.5 * (1.0 - math.cos(math.pi * progress)),
}


def scheduled_value(
    epoch: int,
    start_epoch: int,
    end_epoch: int,
    *,
    start: float,
    end: float,
    schedule: str = "linear",
) -> float:
    """Compute the annealed value for 0-based ``epoch`` (pure in epoch for stateless checkpoint resume)."""
    if schedule not in _SCHEDULES:
        raise ConfigError(f"Anneal.schedule must be one of {sorted(_SCHEDULES)}, got {schedule!r}.")
    if epoch <= start_epoch:
        return start
    if epoch >= end_epoch:
        return end
    progress = (epoch - start_epoch) / (end_epoch - start_epoch)
    return start + (end - start) * _SCHEDULES[schedule](progress)


def _validate_finite_float(value: float, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ConfigError(f"{field} must be a finite number, got {value!r}.")
    return float(value)


def _validate_parameter_path(parameter: str) -> str:
    if not isinstance(parameter, str) or not parameter.strip():
        raise ConfigError(f"Anneal.parameter must be a non-empty string, got {parameter!r}.")
    cleaned = parameter.strip()
    parts = cleaned.split(".")
    if len(parts) > 2 or any(not part or part.startswith("_") for part in parts):
        raise ConfigError(
            "Anneal.parameter must be 'weight', '<attribute>', or '<term>.<attribute>' (public names), "
            f"got {parameter!r}.",
        )
    return cleaned


@callback_registry.register("anneal")
class Anneal(Callback):
    """Anneal a task/loss parameter during training epochs (``after``/``until``: epochs or fraction of ``max_epochs``).

    Applies the schedule strictly during training epochs while keeping the original YAML value active during
    validation and testing so ``val/loss`` stays comparable across epochs and matches ``test/loss``. Values are
    computed purely from ``trainer.current_epoch`` (stateless checkpoint resume) and logged under
    ``schedule/<task>/<parameter>``.

    Args:
        task (str): Name of the configured task whose weight or loss parameter is annealed.
        parameter (str): Target path: ``'weight'``, ``'<attribute>'``, ``'<term>.loss_weight'``, or
            ``'<term>.<attribute>'``.
        start (float): Initial value held until ``after`` epoch (default epoch ``0``).
        end (float): Final value reached at ``until`` epoch (default final epoch) and held afterward.
        schedule (Literal["linear", "cosine"]): Schedule shape between ``start`` and ``end``. Defaults to ``"linear"``.
        after (int | float | None): Optional delay before the schedule begins: integer ``>= 1`` starts at that
            0-based epoch, float in ``(0, 1)`` starts at that fraction of ``max_epochs`` (rounded up),
            ``None`` starts at epoch ``0``.
        until (int | float | None): Optional epoch when ``end`` is reached: integer ``>= 1`` reaches ``end`` at
            that 0-based epoch, float in ``(0, 1)`` reaches ``end`` at that fraction of ``max_epochs`` (rounded up),
            ``None`` reaches ``end`` on the final epoch (``max_epochs - 1``).
    """

    def __init__(
        self,
        task: str,
        parameter: str,
        *,
        start: float,
        end: float,
        schedule: Literal["linear", "cosine"] = "linear",
        after: int | float | None = None,
        until: int | float | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(task, str) or not task.strip():
            raise ConfigError(f"Anneal.task must be a non-empty string, got {task!r}.")
        if schedule not in _SCHEDULES:
            raise ConfigError(f"Anneal.schedule must be one of {sorted(_SCHEDULES)}, got {schedule!r}.")

        self.task = task.strip()
        self.parameter = _validate_parameter_path(parameter)
        self.start = _validate_finite_float(start, field="Anneal.start")
        self.end = _validate_finite_float(end, field="Anneal.end")
        self.schedule = schedule
        self.after = validate_epoch_threshold(after, field="Anneal.after")
        self.until = validate_epoch_threshold(until, field="Anneal.until")

        self._get_value: Callable[[], float] | None = None
        self._set_value: Callable[[float], None] | None = None
        self._base_value: float | None = None
        self._active_value: float | None = None
        self._start_epoch = 0
        self._end_epoch = 0

    def attach_target(self, get_value: Callable[[], float], set_value: Callable[[float], None]) -> None:
        """Bind getter and setter callables for the parameter managed by this schedule."""
        self._get_value = get_value
        self._set_value = set_value

    def resolve_epoch_range(self, max_epochs: int | None) -> tuple[int, int]:
        """Resolve ``(start_epoch, end_epoch)`` against ``max_epochs`` and reject empty/inverted ranges."""
        start_epoch = resolve_epoch_threshold(self.after, max_epochs, field="Anneal.after") or 0
        resolved_until = resolve_epoch_threshold(self.until, max_epochs, field="Anneal.until")
        if resolved_until is None:
            if max_epochs is None or max_epochs < 1:
                raise ConfigError(
                    f"Anneal on '{self.task}.{self.parameter}' without 'until' requires finite "
                    f"training.max_epochs >= 1, got {max_epochs!r}.",
                )
            end_epoch = max_epochs - 1
        else:
            end_epoch = resolved_until

        if end_epoch < start_epoch or (end_epoch == start_epoch and (self.after is not None or self.until is not None)):
            raise ConfigError(
                f"Anneal on '{self.task}.{self.parameter}': ramp end epoch ({end_epoch}) must be greater than "
                f"start epoch ({start_epoch}).",
            )
        return start_epoch, end_epoch

    def on_fit_start(self, trainer: lightning.Trainer, pl_module: lightning.LightningModule) -> None:
        """Verify target attachment, record the base config value, and log the epoch range."""
        del pl_module
        if self._get_value is None or self._set_value is None:
            raise ConfigError(
                f"Anneal target '{self.task}.{self.parameter}' is not attached. "
                "Build via build_experiment() or call attach_target(get_value, set_value).",
            )
        self._base_value = self._get_value()
        self._active_value = None
        self._start_epoch, self._end_epoch = self.resolve_epoch_range(trainer.max_epochs)
        log.info(
            "Annealing %s.%s during training from %g to %g (%s, epochs %d..%d; eval holds %g).",
            self.task,
            self.parameter,
            self.start,
            self.end,
            self.schedule,
            self._start_epoch,
            self._end_epoch,
            self._base_value,
        )

    def on_train_epoch_start(self, trainer: lightning.Trainer, pl_module: lightning.LightningModule) -> None:
        """Apply the epoch's scheduled value for training and log it under ``schedule/<task>/<parameter>``."""
        if self._set_value is None:
            return
        value = scheduled_value(
            trainer.current_epoch,
            self._start_epoch,
            self._end_epoch,
            start=self.start,
            end=self.end,
            schedule=self.schedule,
        )
        self._active_value = value
        self._set_value(value)
        pl_module.log(f"schedule/{self.task}/{self.parameter}", value, on_step=False, on_epoch=True)

    def on_validation_epoch_start(self, trainer: lightning.Trainer, pl_module: lightning.LightningModule) -> None:
        """Restore the base config value during fit validation so ``val/loss`` stays comparable across epochs."""
        del pl_module
        if trainer.state.fn == TrainerFn.FITTING and self._set_value is not None and self._base_value is not None:
            self._set_value(self._base_value)

    def on_validation_epoch_end(self, trainer: lightning.Trainer, pl_module: lightning.LightningModule) -> None:
        """Restore the active training value after mid-epoch validation."""
        del pl_module
        if trainer.state.fn == TrainerFn.FITTING and self._set_value is not None and self._active_value is not None:
            self._set_value(self._active_value)

    def on_train_end(self, trainer: lightning.Trainer, pl_module: lightning.LightningModule) -> None:
        """Restore the base config value when training ends so standalone test/eval sees the original objective."""
        del trainer, pl_module
        if self._set_value is not None and self._base_value is not None:
            self._set_value(self._base_value)
        self._active_value = None
