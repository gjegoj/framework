"""Lightning Trainer construction and rank-zero tracker session lifecycle."""

from __future__ import annotations

import logging
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

import lightning
from lightning.pytorch.callbacks import Callback, ProgressBar

from mlfw.config import ExperimentConfig
from mlfw.core import ConfigError, FrameworkError
from mlfw.pipeline.build import BuiltExperiment, BuiltTest
from mlfw.pipeline.logging import global_rank, log_exception
from mlfw.training import TrackerLogger

log = logging.getLogger(__name__)


def _build_trainer(
    config: ExperimentConfig,
    callbacks: Sequence[Callback],
    loggers: Sequence[TrackerLogger],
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
) -> Generator[tuple[lightning.Trainer, list[TrackerLogger]], None, None]:
    """Create loggers and a Trainer, owning one rank-zero tracker session across fit, test, and export."""
    loggers = [
        TrackerLogger(name, tracker, built.training_module, config.run.output_dir)
        for name, tracker in built.trackers.items()
    ]
    trainer = _build_trainer(config, callbacks, loggers)
    attempted: list[TrackerLogger] = []
    failed = True
    try:
        if loggers and global_rank() == 0:
            snapshot = config.model_dump(mode="json", by_alias=True)
            for logger in loggers:
                # Record before start() so partially initialized destinations still receive finish(failed=True).
                attempted.append(logger)
                _start_tracker(logger, snapshot)
        yield trainer, loggers
        failed = False
    except BaseException as exc:
        log_exception(log, exc)
        raise
    finally:
        error = _finish_trackers(attempted, failed=failed)
    if error is not None:
        raise error
