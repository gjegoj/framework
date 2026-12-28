"""Experiment fit/test orchestration."""

from __future__ import annotations

import logging
import math
import shlex
import sys
from collections.abc import Collection, Generator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import lightning
import torch
from lightning.pytorch.callbacks import Callback, ModelCheckpoint, ProgressBar
from rich.table import Table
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
from mlfw.models.weights import read_state_dict
from mlfw.pipeline.build import (
    BuiltExperiment,
    BuiltExport,
    BuiltTest,
    assemble_experiment,
    assemble_test,
    build_export,
    validate_experiment,
    validate_test,
)
from mlfw.pipeline.export import EXPORT_DIRNAME, EXPORT_STEM, export_assembled_model
from mlfw.pipeline.logging import (
    configure_logging,
    global_rank,
    log_exception,
    log_renderable,
    render_config_panel,
    render_export_table,
    render_test_by_source_table,
    reset_logging,
)
from mlfw.training import TrackerLogger, TrainingModule

log = logging.getLogger(__name__)


def run_experiment(config: ExperimentConfig, *, catalog: ComponentCatalog | None = None) -> RunResult:
    """Run fit and optional test with a complete custom catalog or the process defaults."""
    catalog = validate_experiment(config, catalog=catalog)
    if config.run.checkpoint is not None and not config.run.checkpoint.is_file():
        raise ConfigError(f"Checkpoint file not found: '{config.run.checkpoint}'.")
    if config.run.resume is not None:
        _validate_resume_checkpoint(config.run.resume)
    configure_logging(config.run.log_level, config.run.output_dir / "run.log")
    try:
        lightning.seed_everything(config.run.seed, workers=True)
        built = assemble_experiment(config, catalog)
        loggers = [
            TrackerLogger(name, tracker, built.training_module, config.run.output_dir)
            for name, tracker in built.trackers.items()
        ]
        trainer = _build_trainer(config, built.callbacks, loggers)

        with _tracking_session(config, loggers):
            if sys.argv and sys.argv[0]:
                command = shlex.join((Path(sys.argv[0]).name or sys.argv[0], *sys.argv[1:]))
                log.info("Command: %s", command)
            _persist_resolved_config(config, loggers)
            trainer.fit(built.training_module, datamodule=built.data, ckpt_path=config.run.resume)
            metrics = _extract_scalar_metrics(trainer.callback_metrics)
            best_checkpoint = _best_checkpoint_path(built.callbacks)
            if config.run.test:
                has_test = built.data.dataset_info.split_sizes.get(Stage.TEST, 0) > 0
                if has_test:
                    metrics.update(_evaluate_test_split(trainer, built, best_checkpoint))
                    _finalize_test_evaluation(
                        metrics,
                        module=built.training_module,
                        loggers=loggers,
                        emit_table=True,
                    )
                else:
                    _log_summary_metrics(
                        metrics,
                        stage=Stage.VAL,
                        hidden_keys=built.training_module.hidden_metric_keys(),
                        loggers=loggers,
                    )
            if best_checkpoint is not None:
                log.info("Best checkpoint: %s", best_checkpoint)
                for logger in loggers:
                    logger.log_artifact(best_checkpoint, kind=ArtifactKind.CHECKPOINT)
            exported = _run_post_fit_export(config, built, loggers, best_checkpoint)
            return RunResult(
                run_dir=config.run.output_dir,
                best_checkpoint=best_checkpoint,
                metrics=metrics,
                exported=exported,
            )
    except BaseException as exc:
        log_exception(log, exc)
        raise
    finally:
        reset_logging()


def evaluate_checkpoint_report(
    config: ExperimentConfig,
    *,
    checkpoint: Path,
    catalog: ComponentCatalog | None = None,
    emit_table: bool = False,
) -> tuple[dict[str, float], Table | None, set[str]]:
    """Build the evaluation pipeline from ``config``, load ``checkpoint``, and return metrics with table metadata."""
    checkpoint_path = Path(checkpoint)
    if not checkpoint_path.is_file():
        raise ConfigError(f"Checkpoint file not found: '{checkpoint_path}'.")
    catalog = validate_test(config, catalog=catalog)
    lightning.seed_everything(config.run.seed, workers=True)
    built = assemble_test(config, catalog)
    _load_evaluation_weights(built, checkpoint_path)
    loggers = [
        TrackerLogger(name, tracker, built.training_module, config.run.output_dir)
        for name, tracker in built.trackers.items()
    ]
    trainer = _build_trainer(config, callbacks=(), loggers=loggers)
    with _tracking_session(config, loggers):
        log.info(
            "Evaluating test split (%d samples, checkpoint=%s)",
            built.data.dataset_info.split_sizes[Stage.TEST],
            checkpoint_path,
        )
        trainer.test(built.training_module, datamodule=built.data, verbose=False)
        metrics = _extract_scalar_metrics(trainer.callback_metrics)
        source_table = _finalize_test_evaluation(
            metrics,
            module=built.training_module,
            loggers=loggers,
            emit_table=emit_table,
        )
        source_keys = built.training_module.metrics[Stage.TEST].source_metric_keys()
        return metrics, source_table, source_keys


def evaluate_checkpoint(
    config: ExperimentConfig,
    *,
    checkpoint: Path,
    catalog: ComponentCatalog | None = None,
) -> dict[str, float]:
    """Build the model and evaluation pipeline from ``config``, load ``checkpoint``, and run the test split."""
    metrics, _table, _source_keys = evaluate_checkpoint_report(
        config,
        checkpoint=checkpoint,
        catalog=catalog,
        emit_table=True,
    )
    return metrics


def _validate_resume_checkpoint(path: Path) -> None:
    if not path.is_file():
        raise ConfigError(f"Resume checkpoint not found: '{path}'.")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise ConfigError(f"Failed to read resume checkpoint '{path}': {exc}") from exc
    if not isinstance(payload, Mapping) or "pytorch-lightning_version" not in payload:
        raise ConfigError(
            f"Resume checkpoint '{path}' is not a Lightning checkpoint. "
            "Use run.checkpoint to load model weights instead.",
        )
    if not payload.get("optimizer_states"):
        raise ConfigError(
            f"Resume checkpoint '{path}' contains weights only and no optimizer state. "
            "Use run.checkpoint to load weights, or save full checkpoints with save_weights_only=False.",
        )


def _load_evaluation_weights(built: BuiltTest, checkpoint_path: Path) -> None:
    load_weights(built.model, checkpoint_path)
    tasks = built.training_module.tasks
    if not tasks.state_dict():
        return
    has_task_keys = any(key.startswith("tasks.") for key in read_state_dict(checkpoint_path))
    if has_task_keys or any(True for _ in tasks.parameters()):
        load_weights(tasks, checkpoint_path, root_prefix="tasks.")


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
    checkpoint_path = Path(checkpoint)
    if not checkpoint_path.is_file():
        raise ConfigError(f"Checkpoint file not found: '{checkpoint_path}'.")
    built = build_export(config, catalog=catalog)
    destination = _export_destination(config, output_dir)
    _validate_checkpoint_collision(checkpoint_path, built.exporters, destination)
    return _export_built(config, built, destination=destination, checkpoint=checkpoint_path)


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


@contextmanager
def _tracking_session(config: ExperimentConfig, loggers: Sequence[TrackerLogger]) -> Generator[None, None, None]:
    """Own one session across fit and test, including partially started destinations."""
    if not loggers or global_rank() != 0:
        try:
            yield
        except BaseException as exc:
            log_exception(log, exc)
            raise
        return

    snapshot = config.model_dump(mode="json", by_alias=True)
    attempted: list[TrackerLogger] = []
    failed = True
    try:
        _start_trackers(loggers, snapshot, attempted)
        yield
        failed = False
    except BaseException as exc:
        log_exception(log, exc)
        raise
    finally:
        error = _finish_trackers(attempted, failed=failed)
    if error is not None:
        raise error


def _start_trackers(
    loggers: Sequence[TrackerLogger],
    snapshot: Mapping[str, Any],
    attempted: list[TrackerLogger],
) -> None:
    for logger in loggers:
        # Record before start() so partially initialized destinations still receive finish(failed=True).
        attempted.append(logger)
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


def _persist_resolved_config(config: ExperimentConfig, loggers: Sequence[TrackerLogger]) -> None:
    if global_rank() != 0:
        return
    rendered_config = format_config_yaml(config)
    config.run.output_dir.mkdir(parents=True, exist_ok=True)
    config_path = config.run.output_dir / "config.yaml"
    config_path.write_text(rendered_config, encoding="utf-8")
    log_renderable(log, render_config_panel(rendered_config), "Resolved config:")
    for logger in loggers:
        logger.log_artifact(config_path, kind=ArtifactKind.CONFIG)


def _best_checkpoint_path(callbacks: Sequence[Callback]) -> Path | None:
    checkpoint = next((callback for callback in callbacks if isinstance(callback, ModelCheckpoint)), None)
    if checkpoint is None or not checkpoint.best_model_path:
        return None
    return Path(checkpoint.best_model_path)


def _evaluate_test_split(
    trainer: lightning.Trainer,
    built: BuiltExperiment,
    best_checkpoint: Path | None,
) -> dict[str, float]:
    test_size = built.data.dataset_info.split_sizes.get(Stage.TEST, 0)
    if test_size <= 0:
        return {}
    log.info(
        "Evaluating test split (%d samples, checkpoint=%s)",
        test_size,
        best_checkpoint or "current weights",
    )
    trainer.test(
        built.training_module,
        datamodule=built.data,
        ckpt_path="best" if best_checkpoint is not None else None,
        verbose=False,
    )
    return _extract_scalar_metrics(trainer.callback_metrics)


def _extract_scalar_metrics(raw_metrics: Mapping[str, Any]) -> dict[str, float]:
    return {
        name: float(value.detach().cpu().item()) if isinstance(value, Tensor) else float(value)
        for name, value in raw_metrics.items()
    }


def _finalize_test_evaluation(
    metrics: Mapping[str, float],
    *,
    module: TrainingModule,
    loggers: Sequence[TrackerLogger],
    emit_table: bool,
) -> Table | None:
    test_metrics = module.metrics[Stage.TEST]
    table = (
        render_test_by_source_table(metrics, test_metrics.sources, test_metrics.source_metric_entries())
        if test_metrics.sources
        else None
    )
    if emit_table and table is not None:
        log_renderable(log, table)
    _log_summary_metrics(
        metrics,
        stage=Stage.TEST,
        hidden_keys=module.hidden_metric_keys(),
        loggers=loggers,
    )
    return table


def _log_summary_metrics(
    metrics: Mapping[str, float],
    *,
    stage: Stage,
    hidden_keys: Collection[str],
    loggers: Sequence[TrackerLogger],
) -> None:
    summary = _extract_summary_metrics(metrics, stage=stage, hidden_keys=hidden_keys)
    if not summary:
        return
    log.info("Logged %d summary metrics (%s)", len(summary), stage)
    for logger in loggers:
        logger.log_summary(summary)


def _extract_summary_metrics(
    metrics: Mapping[str, float],
    *,
    stage: Stage,
    hidden_keys: Collection[str],
) -> dict[str, float]:
    """Select finite headline metrics for ``stage``, strip its prefix, and round to 3 significant digits."""
    prefix = f"{stage}/"
    summary: dict[str, float] = {}
    for key in sorted(metrics):
        if key in hidden_keys or not key.startswith(prefix):
            continue
        value = float(metrics[key])
        if not math.isfinite(value):
            continue
        rounded = float(f"{value:.3g}")
        summary[key.removeprefix(prefix)] = 0.0 if rounded == 0.0 else rounded
    return summary


def _run_post_fit_export(
    config: ExperimentConfig,
    built: BuiltExperiment,
    loggers: Sequence[TrackerLogger],
    best_checkpoint: Path | None,
) -> dict[str, Path]:
    if not built.exporters or global_rank() != 0:
        return {}
    destination = _export_destination(config)
    manifest = _export_built(config, built, destination=destination, checkpoint=best_checkpoint)
    log_renderable(log, render_export_table(manifest), "Exported:")
    _upload_export_artifacts(loggers, destination, manifest)
    export_dir = destination.parent
    return {record.name: export_dir / record.file for record in manifest.artifacts}


def _export_destination(config: ExperimentConfig, output_dir: Path | None = None) -> Path:
    target_dir = output_dir if output_dir is not None else config.run.output_dir / EXPORT_DIRNAME
    return target_dir / EXPORT_STEM


def _export_built(
    config: ExperimentConfig,
    built: BuiltExperiment | BuiltExport,
    *,
    destination: Path,
    checkpoint: Path | None = None,
) -> ExportManifest:
    if checkpoint is not None:
        load_weights(built.model, checkpoint)
    if built.adapter is not None:
        built.adapter.merge()
        built.model.refresh_feature_hooks()
    return export_assembled_model(
        config,
        model=built.model,
        tasks=built.tasks,
        prepared=built.prepared,
        exporters=built.exporters,
        destination=destination,
    )


def _upload_export_artifacts(
    loggers: Sequence[TrackerLogger],
    destination: Path,
    manifest: ExportManifest,
) -> None:
    export_dir = destination.parent
    # Upload the manifest last so a remote copy never describes artifacts that failed to arrive.
    for logger in loggers:
        all_uploaded = True
        for record in manifest.artifacts:
            sidecars = tuple(export_dir / sidecar for sidecar in record.sidecars)
            if not logger.log_artifact(export_dir / record.file, sidecars=sidecars, kind=ArtifactKind.EXPORT):
                all_uploaded = False
        if all_uploaded:
            logger.log_artifact(append_suffix(destination, MANIFEST_SUFFIX), kind=ArtifactKind.EXPORT)


def _validate_checkpoint_collision(
    checkpoint_path: Path,
    exporters: Mapping[str, Exporter],
    destination: Path,
) -> None:
    resolved_checkpoint = checkpoint_path.resolve()
    if append_suffix(destination, MANIFEST_SUFFIX).resolve() == resolved_checkpoint:
        raise ConfigError(
            f"Export manifest would overwrite the input checkpoint '{checkpoint_path}'. Choose another --output-dir.",
        )
    for name, exporter in exporters.items():
        artifact = exporter.artifact_path(destination)
        protected = (artifact, *exporter.sidecar_files(artifact))
        if any(path.resolve() == resolved_checkpoint for path in protected):
            raise ConfigError(
                f"export.{name} would overwrite the input checkpoint '{checkpoint_path}'. Choose another --output-dir.",
            )
