"""Experiment fit/test orchestration."""

from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import lightning
from lightning.pytorch.callbacks import ModelCheckpoint, ProgressBar
from torch import Tensor

from mlfw.config import ExperimentConfig, format_config_yaml
from mlfw.core import ComponentCatalog, ConfigError, FrameworkError, RunResult, Stage
from mlfw.pipeline.build import _assemble_experiment, validate_experiment
from mlfw.pipeline.logging import configure_logging, global_rank, log_file_only, reset_logging
from mlfw.training import TrackerLogger

log = logging.getLogger(__name__)


def _extract_scalar_metrics(raw_metrics: Mapping[str, Any]) -> dict[str, float]:
    return {
        name: float(value.detach().cpu().item()) if isinstance(value, Tensor) else float(value)
        for name, value in raw_metrics.items()
    }


@contextmanager
def _tracking(config: ExperimentConfig, loggers: list[TrackerLogger]) -> Iterator[None]:
    """Own one session across fit and test, including partially started destinations."""
    if not loggers or global_rank() != 0:
        yield
        return

    snapshot = config.model_dump(mode="json", by_alias=True)
    attempted: list[TrackerLogger] = []
    failed = True
    try:
        for logger in loggers:
            attempted.append(logger)
            try:
                logger.tracker.start(snapshot)
            except ConfigError as exc:
                raise ConfigError(f"tracking.{logger.destination}: {exc}") from exc
            except Exception as exc:
                raise FrameworkError(f"tracking.{logger.destination} failed to start: {exc}") from exc
        yield
        failed = False
    finally:
        error = next((item.error for item in attempted if item.error is not None), None)
        for logger in attempted:
            try:
                logger.tracker.finish(failed=failed or logger.error is not None)
            except Exception as exc:
                log.exception("tracking.%s failed to finish", logger.destination)
                if error is None:
                    error = FrameworkError(f"tracking.{logger.destination} failed to finish: {exc}")
    if error is not None:
        raise error


def run_experiment(config: ExperimentConfig, *, catalog: ComponentCatalog | None = None) -> RunResult:
    """Run fit and optional test with a complete custom catalog or the process defaults."""
    catalog = validate_experiment(config, catalog=catalog)
    configure_logging(config.run.log_level, config.run.output_dir / "run.log")
    try:
        lightning.seed_everything(config.run.seed, workers=True)
        built = _assemble_experiment(config, catalog)
        loggers = [
            TrackerLogger(name, tracker, built.training_module, config.run.output_dir)
            for name, tracker in built.trackers.items()
        ]
        trainer_kwargs = config.training.trainer_kwargs()
        if "enable_progress_bar" not in config.training.extra_kwargs() and any(
            isinstance(callback, ProgressBar) for callback in built.callbacks
        ):
            trainer_kwargs["enable_progress_bar"] = True
        try:
            trainer = lightning.Trainer(
                default_root_dir=config.run.output_dir,
                callbacks=built.callbacks,
                logger=loggers or False,
                **trainer_kwargs,
            )
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"Invalid Trainer option in training config: {exc}") from exc

        with _tracking(config, loggers):
            if global_rank() == 0:
                rendered_config = format_config_yaml(config)
                config.run.output_dir.mkdir(parents=True, exist_ok=True)
                (config.run.output_dir / "config.yaml").write_text(rendered_config, encoding="utf-8")
                log_file_only(log, f"Resolved config:\n{rendered_config.rstrip()}")

            trainer.fit(built.training_module, datamodule=built.data)
            metrics = _extract_scalar_metrics(trainer.callback_metrics)

            checkpoint = next((callback for callback in built.callbacks if isinstance(callback, ModelCheckpoint)), None)
            best_checkpoint = checkpoint.best_model_path if checkpoint is not None else ""
            test_size = built.data.dataset_info.split_sizes.get(Stage.TEST, 0)
            if test_size > 0:
                log.info(
                    "Evaluating test split (%d samples, checkpoint=%s)",
                    test_size,
                    best_checkpoint or "current weights",
                )
                trainer.test(
                    built.training_module,
                    datamodule=built.data,
                    ckpt_path="best" if best_checkpoint else None,
                    verbose=False,
                )
                metrics.update(_extract_scalar_metrics(trainer.callback_metrics))

            if metrics:
                summary = "\n".join(f"  {name}: {value:.6f}" for name, value in sorted(metrics.items()))
                log_file_only(log, f"Final metrics:\n{summary}")
            if best_checkpoint:
                log.info("Best checkpoint: %s", best_checkpoint)
            return RunResult(
                run_dir=config.run.output_dir,
                best_checkpoint=Path(best_checkpoint) if best_checkpoint else None,
                metrics=metrics,
            )
    finally:
        reset_logging()
