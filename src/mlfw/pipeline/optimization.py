"""Optimizer and LR scheduler validation and factory wiring from ExperimentConfig."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from torch.optim import Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR, OneCycleLR, ReduceLROnPlateau
from torch.optim.optimizer import ParamsT

from mlfw.config import ExperimentConfig, SchedulerConfig, instantiate, resolve_callable
from mlfw.core import Category, ComponentCatalog, ConfigError, RegistryError
from mlfw.pipeline.tasks import validate_loss_monitor
from mlfw.training import WarmupCosineLR
from mlfw.training.optimization import OptimizerFactory, SchedulerFactory, TrainingDuration

LEARNING_RATE_KEY = "lr"
_COSINE_SCHEDULERS = (CosineAnnealingLR, WarmupCosineLR)
_ONECYCLE_DURATION_KEYS = frozenset({"total_steps", "epochs", "steps_per_epoch"})


def scheduler_param_sources(target: Callable[..., Any]) -> dict[str, str]:
    """Return constructor parameter names the framework can derive for ``target``, mapped to source names."""
    if target is OneCycleLR:
        return {"max_lr": "optimizer", "total_steps": "training"}
    if target in _COSINE_SCHEDULERS:
        return {"T_max": "training"}
    return {}


def missing_scheduler_params(target: Callable[..., Any], written: Mapping[str, Any]) -> tuple[str, ...]:
    """Return derived parameter names absent from user-written scheduler kwargs."""
    sources = scheduler_param_sources(target)
    if not sources:
        return ()
    has_onecycle_duration = target is OneCycleLR and bool(written.keys() & _ONECYCLE_DURATION_KEYS)
    return tuple(
        name for name in sources if name not in written and not (name == "total_steps" and has_onecycle_duration)
    )


def resolve_scheduler(scheduler: SchedulerConfig, catalog: ComponentCatalog) -> Callable[..., Any] | None:
    """Resolve the configured scheduler target, returning ``None`` when lookup fails so schema validation reports it."""
    try:
        return resolve_callable(scheduler, catalog.lookup(Category.SCHEDULERS))
    except (ConfigError, RegistryError):
        return None


def validate_scheduler(config: ExperimentConfig, target: Callable[..., Any]) -> None:
    """Validate scheduler cadence, monitor, duration options, and per-task LR compatibility."""
    scheduler = config.training.scheduler
    if scheduler is None:
        return
    written = scheduler.extra_kwargs()

    if isinstance(target, type) and issubclass(target, ReduceLROnPlateau):
        _validate_plateau(config, scheduler)
        return
    if scheduler.monitor is not None:
        raise ConfigError(f"training.scheduler ({scheduler.target}) does not support 'monitor'; remove it.")

    if target is OneCycleLR:
        _validate_onecycle(config, scheduler, written)
        return

    if target in _COSINE_SCHEDULERS and "T_max" not in written and scheduler.frequency != 1:
        raise ConfigError(
            f"training.scheduler ({scheduler.target}) requires frequency=1 when T_max is derived "
            f"(got {scheduler.frequency})."
        )


def build_optimization(
    config: ExperimentConfig,
    catalog: ComponentCatalog,
) -> tuple[OptimizerFactory, SchedulerFactory | None]:
    """Build lazy optimizer and optional LR scheduler factories from validated config."""
    optimizer_config = config.training.optimizer
    optimizer_registry = catalog.lookup(Category.OPTIMIZERS)

    def optimizer_factory(params: ParamsT) -> Optimizer:
        try:
            optimizer = instantiate(optimizer_config, optimizer_registry, params=params)
        except (TypeError, ValueError, ZeroDivisionError) as exc:
            raise ConfigError(f"training.optimizer ({optimizer_config.target}): {exc}") from exc
        if not isinstance(optimizer, Optimizer):
            raise ConfigError(
                f"training.optimizer ({optimizer_config.target}) must build a torch.optim.Optimizer, "
                f"got {type(optimizer).__name__}."
            )
        return optimizer

    scheduler_config = config.training.scheduler
    if scheduler_config is None:
        return optimizer_factory, None

    scheduler_registry = catalog.lookup(Category.SCHEDULERS)
    target = resolve_callable(scheduler_config, scheduler_registry)
    derived = missing_scheduler_params(target, scheduler_config.extra_kwargs())

    def scheduler_factory(optimizer: Optimizer, duration: TrainingDuration) -> dict[str, Any]:
        extra: dict[str, Any] = {}
        if "max_lr" in derived:
            extra["max_lr"] = [float(group["lr"]) for group in optimizer.param_groups]
        if "total_steps" in derived:
            extra["total_steps"] = duration("step")
        if "T_max" in derived:
            extra["T_max"] = duration(scheduler_config.interval)

        try:
            scheduler = instantiate(scheduler_config, scheduler_registry, optimizer=optimizer, **extra)
        except (TypeError, ValueError, ZeroDivisionError) as exc:
            raise ConfigError(f"training.scheduler ({scheduler_config.target}): {exc}") from exc

        policy: dict[str, Any] = {
            "scheduler": scheduler,
            "name": LEARNING_RATE_KEY,
            "interval": scheduler_config.interval,
            "frequency": scheduler_config.frequency,
        }
        if scheduler_config.monitor is not None:
            policy["monitor"] = scheduler_config.monitor.strip()
        return policy

    return optimizer_factory, scheduler_factory


def _validate_plateau(config: ExperimentConfig, scheduler: SchedulerConfig) -> None:
    if not scheduler.monitor or not scheduler.monitor.strip():
        raise ConfigError(f"training.scheduler ({scheduler.target}) requires a nonblank 'monitor' (e.g. val/loss).")
    if scheduler.interval != "epoch":
        raise ConfigError(f"training.scheduler ({scheduler.target}) reacts to epoch metrics and needs interval: epoch.")

    monitor = scheduler.monitor.strip()
    validate_loss_monitor(config, monitor, path="training.scheduler")
    if not monitor.startswith("val/"):
        return

    trainer_kwargs = config.training.extra_kwargs()
    limit_val_batches = trainer_kwargs.get("limit_val_batches")
    if not isinstance(limit_val_batches, bool) and limit_val_batches == 0:
        raise ConfigError(
            f"training.scheduler ({scheduler.target}) monitors '{monitor}', "
            f"but validation is disabled (training.limit_val_batches={limit_val_batches!r})."
        )
    check_val_every_n_epoch = trainer_kwargs.get("check_val_every_n_epoch")
    val_check_interval = trainer_kwargs.get("val_check_interval")
    if (
        val_check_interval is None
        and not isinstance(check_val_every_n_epoch, bool)
        and isinstance(check_val_every_n_epoch, int)
        and check_val_every_n_epoch > 1
        and scheduler.frequency % check_val_every_n_epoch != 0
    ):
        raise ConfigError(
            f"training.scheduler ({scheduler.target}) frequency={scheduler.frequency} must be a multiple of "
            f"training.check_val_every_n_epoch={check_val_every_n_epoch} when monitoring '{monitor}'."
        )


def _validate_onecycle(config: ExperimentConfig, scheduler: SchedulerConfig, written: Mapping[str, Any]) -> None:
    if scheduler.interval != "step":
        raise ConfigError(f"training.scheduler ({scheduler.target}) requires interval: step.")
    duration_keys = written.keys() & _ONECYCLE_DURATION_KEYS
    if duration_keys not in (set(), {"total_steps"}, {"epochs", "steps_per_epoch"}):
        raise ConfigError(
            f"training.scheduler ({scheduler.target}) expects total_steps, both epochs and steps_per_epoch, "
            "or no duration to use the training run."
        )
    task_lr_names = [name for name, task in config.tasks.items() if task.lr is not None]
    if "max_lr" in written and task_lr_names:
        formatted = ", ".join(f"tasks.{name}.lr" for name in task_lr_names)
        raise ConfigError(
            f"training.scheduler.max_lr conflicts with {formatted}. "
            "Remove max_lr to use optimizer and task rates as scheduler peaks."
        )
