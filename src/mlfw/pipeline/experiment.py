"""Experiment fit/test orchestration."""

from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

import lightning
from lightning.pytorch.callbacks import ModelCheckpoint, ProgressBar
from torch import Tensor

from mlfw.config import ExperimentConfig, format_config_yaml
from mlfw.core import (
    ArtifactKind,
    ComponentCatalog,
    ConfigError,
    FrameworkError,
    RunResult,
    Stage,
)
from mlfw.export import MANIFEST_SUFFIX, Exporter, ExportManifest, append_suffix
from mlfw.models import load_weights
from mlfw.pipeline.build import BuiltExperiment, _assemble_experiment, build_export, validate_experiment
from mlfw.pipeline.export import EXPORT_DIRNAME, EXPORT_STEM, export_assembled_model
from mlfw.pipeline.logging import configure_logging, global_rank, log_file_only, reset_logging
from mlfw.tasks import Task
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


def _run_post_fit_export(
    config: ExperimentConfig,
    built: BuiltExperiment,
    loggers: Sequence[TrackerLogger],
    best_checkpoint: str,
) -> dict[str, Path]:
    if not built.exporters or global_rank() != 0:
        return {}
    if best_checkpoint:
        load_weights(built.training_module.model, best_checkpoint)
    export_dir = config.run.output_dir / EXPORT_DIRNAME
    destination = export_dir / EXPORT_STEM
    tasks = {name: cast(Task, module) for name, module in built.training_module.tasks.items()}
    manifest = export_assembled_model(
        config,
        model=built.training_module.model,
        tasks=tasks,
        prepared=built.prepared,
        exporters=built.exporters,
        destination=destination,
    )
    # Upload the manifest last so a remote copy never describes artifacts that failed to arrive.
    for logger in loggers:
        all_uploaded = True
        for record in manifest.artifacts:
            sidecars = tuple(export_dir / sidecar for sidecar in record.sidecars)
            if not logger.log_artifact(export_dir / record.file, sidecars=sidecars, kind=ArtifactKind.EXPORT):
                all_uploaded = False
        if all_uploaded:
            logger.log_artifact(append_suffix(destination, MANIFEST_SUFFIX), kind=ArtifactKind.EXPORT)
    return {record.name: export_dir / record.file for record in manifest.artifacts}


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
                config_path = config.run.output_dir / "config.yaml"
                config_path.write_text(rendered_config, encoding="utf-8")
                log_file_only(log, f"Resolved config:\n{rendered_config.rstrip()}")
                for logger in loggers:
                    logger.log_artifact(config_path, kind=ArtifactKind.CONFIG)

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
                if global_rank() == 0:
                    for logger in loggers:
                        logger.log_artifact(Path(best_checkpoint), kind=ArtifactKind.CHECKPOINT)

            exported = _run_post_fit_export(config, built, loggers, best_checkpoint)

            return RunResult(
                run_dir=config.run.output_dir,
                best_checkpoint=Path(best_checkpoint) if best_checkpoint else None,
                metrics=metrics,
                exported=exported,
            )
    finally:
        reset_logging()


def _check_checkpoint_collision(checkpoint: Path, exporters: Mapping[str, Exporter], destination: Path) -> None:
    source = checkpoint.resolve()
    if append_suffix(destination, MANIFEST_SUFFIX).resolve() == source:
        raise ConfigError(
            f"Export manifest would overwrite the input checkpoint '{checkpoint}'. Choose another --output-dir.",
        )
    for name, exporter in exporters.items():
        artifact = exporter.artifact_path(destination)
        protected = (artifact, *exporter.sidecar_files(artifact))
        if any(path.resolve() == source for path in protected):
            raise ConfigError(
                f"export.{name} would overwrite the input checkpoint '{checkpoint}'. Choose another --output-dir.",
            )


def export_checkpoint(
    config: ExperimentConfig,
    *,
    checkpoint: Path,
    output_dir: Path | None = None,
    catalog: ComponentCatalog | None = None,
) -> ExportManifest:
    """Build the model from ``config``, strictly load ``checkpoint``, and run configured exporters."""
    if not config.export:
        raise ConfigError("No export targets configured. Add entries under 'export' or pass CLI overrides.")
    if not Path(checkpoint).is_file():
        raise ConfigError(f"Checkpoint file not found: '{checkpoint}'.")
    built = build_export(config, catalog=catalog)
    target_dir = output_dir if output_dir is not None else config.run.output_dir / EXPORT_DIRNAME
    destination = target_dir / EXPORT_STEM
    _check_checkpoint_collision(checkpoint, built.exporters, destination)
    load_weights(built.model, checkpoint)
    return export_assembled_model(
        config,
        model=built.model,
        tasks=built.tasks,
        prepared=built.prepared,
        exporters=built.exporters,
        destination=destination,
    )
