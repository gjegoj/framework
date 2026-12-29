"""Lightning Trainer construction, profiler setup, and rank-zero tracker session lifecycle."""

from __future__ import annotations

import inspect
import logging
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import lightning
import torch
from lightning.pytorch.callbacks import Callback, ProgressBar
from lightning.pytorch.profilers import AdvancedProfiler, Profiler, PyTorchProfiler, SimpleProfiler
from lightning.pytorch.utilities.exceptions import MisconfigurationException

from mlfw.config import ExperimentConfig
from mlfw.core import ConfigError, FrameworkError
from mlfw.pipeline.logging import global_rank, log_exception
from mlfw.training import TrackerLogger

if TYPE_CHECKING:
    from mlfw.pipeline.build import BuiltExperiment, BuiltTest

log = logging.getLogger(__name__)

_PROFILERS: Mapping[str, type[Profiler]] = {
    "simple": SimpleProfiler,
    "advanced": AdvancedProfiler,
    "pytorch": PyTorchProfiler,
}
_PYTORCH_PROFILER_KEYS: frozenset[str] = (
    frozenset(inspect.signature(PyTorchProfiler.__init__).parameters)
    | frozenset(inspect.signature(torch.profiler.profile.__init__).parameters)
    | frozenset({"export_to_flame_graph", "metric"})
) - {"self", "profiler_kwargs"}


def build_profiler(config: ExperimentConfig) -> Profiler | None:
    """Build the configured Lightning profiler without touching the filesystem."""
    profiler_cfg = config.training.profiler
    if profiler_cfg is None:
        return None
    profiler_cls = _PROFILERS[profiler_cfg.kind]
    kwargs = profiler_cfg.extra_kwargs()
    kwargs["dirpath"] = profiler_cfg.dirpath if profiler_cfg.dirpath is not None else config.run.output_dir / "profiler"
    kwargs["filename"] = profiler_cfg.filename
    if profiler_cfg.kind == "pytorch":
        allowed_keys = _PYTORCH_PROFILER_KEYS
    else:
        allowed_keys = frozenset(inspect.signature(profiler_cls.__init__).parameters) - {"self"}
    unknown = sorted(set(kwargs) - allowed_keys)
    if unknown:
        raise ConfigError(f"training.profiler.{unknown[0]} is not a valid {profiler_cls.__name__} option.")
    if profiler_cfg.kind == "pytorch":
        kwargs.setdefault("record_shapes", True)
        kwargs.setdefault("profile_memory", True)
        kwargs.setdefault("row_limit", 40)
    try:
        return profiler_cls(**kwargs)
    except (TypeError, ValueError, KeyError, MisconfigurationException) as exc:
        raise ConfigError(f"Invalid training.profiler option for {profiler_cfg.kind!r}: {exc}") from exc


def _build_trainer(
    config: ExperimentConfig,
    callbacks: Sequence[Callback],
    loggers: Sequence[TrackerLogger],
    profiler: Profiler | None = None,
) -> lightning.Trainer:
    trainer_kwargs = config.training.trainer_kwargs()
    # Respect explicit config, but opt back in when a ProgressBar callback is declared without disabling it.
    if "enable_progress_bar" not in config.training.extra_kwargs() and any(
        isinstance(callback, ProgressBar) for callback in callbacks
    ):
        trainer_kwargs["enable_progress_bar"] = True
    try:
        return lightning.Trainer(
            default_root_dir=config.run.output_dir,
            callbacks=list(callbacks),
            logger=list(loggers) or False,
            profiler=profiler,
            **trainer_kwargs,
        )
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"Invalid Trainer option in training config: {exc}") from exc


def _start_tracker(logger: TrackerLogger, snapshot: Mapping[str, Any]) -> None:
    try:
        logger.tracker.start(snapshot)
    except ConfigError as exc:
        raise ConfigError(f"tracking.{logger.destination}: {exc}") from exc
    except Exception as exc:
        raise FrameworkError(f"tracking.{logger.destination} failed to start: {exc}") from exc


def _finish_trackers(attempted: Sequence[TrackerLogger], *, failed: bool) -> BaseException | None:
    error: BaseException | None = next((item.error for item in attempted if item.error is not None), None)
    for logger in attempted:
        try:
            logger.tracker.finish(failed=failed or logger.error is not None)
        except Exception as exc:
            log.exception("tracking.%s failed to finish", logger.destination)
            if error is None:
                error = FrameworkError(f"tracking.{logger.destination} failed to finish: {exc}")
    return error


@contextmanager
def trainer_session(
    config: ExperimentConfig,
    built: BuiltExperiment | BuiltTest,
    *,
    callbacks: Sequence[Callback] = (),
    profiler: Profiler | None = None,
) -> Generator[tuple[lightning.Trainer, list[TrackerLogger]]]:
    """Create loggers and a Trainer, owning one rank-zero tracker session across fit, test, and export."""
    loggers = [
        TrackerLogger(name, tracker, built.training_module, config.run.output_dir)
        for name, tracker in built.trackers.items()
    ]
    trainer = _build_trainer(config, callbacks, loggers, profiler=profiler)
    attempted: list[TrackerLogger] = []
    failed = True
    try:
        if loggers and global_rank() == 0:
            snapshot = config.model_dump(mode="json", by_alias=True)
            for logger in loggers:
                # Record before start() so partially initialized destinations still receive finish(failed=True).
                attempted.append(logger)
                _start_tracker(logger, snapshot)
        if profiler is not None and global_rank() == 0:
            target = profiler.dirpath if profiler.filename else "logs"
            log.info("Profiler enabled (%s): output -> %s", type(profiler).__name__, target)
        yield trainer, loggers
        failed = False
    except BaseException as exc:
        log_exception(log, exc)
        raise
    finally:
        error = _finish_trackers(attempted, failed=failed)
    if error is not None:
        raise error
