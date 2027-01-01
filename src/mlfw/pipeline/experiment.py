"""Experiment fit, evaluation, and export orchestration."""

from __future__ import annotations

import logging
import math
import shlex
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import lightning
import torch
from lightning.pytorch.callbacks import Callback, ModelCheckpoint
from torch import Tensor

from mlfw.config import ExperimentConfig, RunConfig, format_config_yaml
from mlfw.core import (
    ArtifactKind,
    ComponentCatalog,
    ConfigError,
    EvaluationResult,
    RunResult,
    Stage,
)
from mlfw.export import MANIFEST_SUFFIX, ExportManifest, append_suffix
from mlfw.models import load_weights
from mlfw.models.weights import apply_state_dict, read_state_dict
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
from mlfw.pipeline.cache import cached_files
from mlfw.pipeline.export import export_assembled_model, export_destination, validate_checkpoint_collision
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
from mlfw.pipeline.trainer import trainer_session
from mlfw.training import TrackerLogger, TrainingModule

log = logging.getLogger(__name__)

_RUN_CONFIG_NAME = "config.yaml"


def run_experiment(
    config: ExperimentConfig,
    *,
    catalog: ComponentCatalog | None = None,
    extra_callbacks: Sequence[Callback] = (),
) -> RunResult:
    """Run fit and optional test with a complete custom catalog or the process defaults.

    Args:
        config (ExperimentConfig): Validated experiment configuration.
        catalog (ComponentCatalog | None): Optional component catalog; defaults to process builtins.
        extra_callbacks (Sequence[Callback]): Additional Lightning callbacks attached to the trainer.
    """
    catalog = validate_experiment(config, catalog=catalog)
    run = config.run
    if run.checkpoint is not None:
        _require_checkpoint(run.checkpoint)
    if run.resume is not None:
        _validate_resume_checkpoint(run.resume)
    elif global_rank() == 0 and (run.output_dir / _RUN_CONFIG_NAME).exists():
        raise _existing_run_error(run)
    try:
        configure_logging(run.log_level, run.output_dir / "run.log")
        lightning.seed_everything(run.seed, workers=True)
        built = assemble_experiment(config, catalog)
        input_checkpoint = run.checkpoint or run.resume
        if built.exporters and input_checkpoint is not None:
            validate_checkpoint_collision(input_checkpoint, built.exporters, export_destination(run.output_dir))
        with trainer_session(
            config,
            built,
            callbacks=[*built.callbacks, *extra_callbacks],
            profiler=built.profiler,
        ) as (trainer, loggers):
            _record_run_start(config, loggers)
            with cached_files(config, built.prepared, num_devices=trainer.num_devices):
                return _fit_and_publish(config, built, trainer, loggers)
    except BaseException as exc:
        log_exception(log, exc)
        raise
    finally:
        reset_logging()


def evaluate_checkpoint(
    config: ExperimentConfig,
    *,
    checkpoint: Path,
    catalog: ComponentCatalog | None = None,
) -> EvaluationResult:
    """Evaluate the model and task weights from one checkpoint on the test split."""
    checkpoint_path = Path(checkpoint)
    _require_checkpoint(checkpoint_path)
    catalog = validate_test(config, catalog=catalog)
    lightning.seed_everything(config.run.seed, workers=True)
    built = assemble_test(config, catalog)
    _load_evaluation_weights(built, checkpoint_path)
    with trainer_session(config, built) as (trainer, loggers):
        return _run_test(built, trainer, loggers)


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
    _require_checkpoint(checkpoint_path)
    built = build_export(config, catalog=catalog)
    destination = export_destination(config.run.output_dir, export_dir=output_dir)
    return _write_export(config, built, destination=destination, checkpoint=checkpoint_path)


def _fit_and_publish(
    config: ExperimentConfig,
    built: BuiltExperiment,
    trainer: lightning.Trainer,
    loggers: Sequence[TrackerLogger],
) -> RunResult:
    trainer.fit(built.training_module, datamodule=built.data, ckpt_path=config.run.resume)
    metrics = _read_metrics(trainer)
    best_checkpoint: Path | None = None
    for callback in built.callbacks:
        if isinstance(callback, ModelCheckpoint) and callback.best_model_path:
            best_checkpoint = Path(callback.best_model_path)
            break

    by_source: dict[str, dict[str, float]] = {}
    if config.run.test:
        if built.data.dataset_info.split_sizes.get(Stage.TEST, 0) > 0:
            evaluation = _run_test(built, trainer, loggers, restore_from=best_checkpoint)
            metrics.update(evaluation.metrics)
            by_source = evaluation.by_source
            table = render_test_by_source_table(evaluation)
            if table is not None:
                log_renderable(log, table)
        else:
            _log_summary(metrics, stage=Stage.VAL, module=built.training_module, loggers=loggers)

    if best_checkpoint is not None:
        log.info("Best checkpoint: %s", best_checkpoint)
        for logger in loggers:
            logger.log_artifact(best_checkpoint, kind=ArtifactKind.CHECKPOINT)

    exported: dict[str, Path] = {}
    if built.exporters and global_rank() == 0:
        destination = export_destination(config.run.output_dir)
        manifest = _write_export(config, built, destination=destination, checkpoint=best_checkpoint)
        log_renderable(log, render_export_table(manifest), "Exported:")
        _upload_export(loggers, destination, manifest)
        export_dir = destination.parent
        exported = {record.name: export_dir / record.file for record in manifest.artifacts}

    return RunResult(
        run_dir=config.run.output_dir,
        best_checkpoint=best_checkpoint,
        metrics=metrics,
        by_source=by_source,
        exported=exported,
    )


def _run_test(
    built: BuiltExperiment | BuiltTest,
    trainer: lightning.Trainer,
    loggers: Sequence[TrackerLogger],
    *,
    restore_from: Path | None = None,
) -> EvaluationResult:
    module = built.training_module
    log.info("Evaluating test split (%d samples)", built.data.dataset_info.split_sizes[Stage.TEST])
    trainer.test(module, datamodule=built.data, ckpt_path=restore_from, verbose=False)
    metrics = _read_metrics(trainer)
    test_metrics = module.metrics[Stage.TEST]
    by_source: dict[str, dict[str, float]] = {source: {} for source in test_metrics.sources}
    for key, (source, metric_path) in test_metrics.source_metric_entries().items():
        if key in metrics:
            by_source[source][f"test/{metric_path}"] = metrics.pop(key)
    _log_summary(metrics, stage=Stage.TEST, module=module, loggers=loggers)
    return EvaluationResult(metrics=metrics, by_source=by_source)


def _require_checkpoint(path: Path) -> None:
    if not path.is_file():
        raise ConfigError(f"Checkpoint file not found: '{path}'.")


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
    state = read_state_dict(checkpoint_path)
    apply_state_dict(built.model, state, source=checkpoint_path)
    tasks = built.training_module.tasks
    if not tasks.state_dict():
        return
    has_task_keys = any(key.startswith("tasks.") for key in state)
    if has_task_keys or next(tasks.parameters(), None) is not None:
        apply_state_dict(tasks, state, source=checkpoint_path, root_prefix="tasks.")


def _existing_run_error(run: RunConfig) -> ConfigError:
    return ConfigError(
        f"Cannot start run '{run.name}' because '{run.output_dir / _RUN_CONFIG_NAME}' already exists. "
        "Choose a new run.name or run.output_dir, or set run.resume to a full checkpoint to continue training."
    )


def _record_run_start(config: ExperimentConfig, loggers: Sequence[TrackerLogger]) -> None:
    if sys.argv and sys.argv[0]:
        command = shlex.join((Path(sys.argv[0]).name or sys.argv[0], *sys.argv[1:]))
        log.info("Command: %s", command)
    if global_rank() != 0:
        return
    rendered_config = format_config_yaml(config)
    config.run.output_dir.mkdir(parents=True, exist_ok=True)
    config_path = config.run.output_dir / _RUN_CONFIG_NAME
    # Another launch may have saved its config while this one was assembling the experiment.
    try:
        with config_path.open("x" if config.run.resume is None else "w", encoding="utf-8") as file:
            file.write(rendered_config)
    except FileExistsError as exc:
        raise _existing_run_error(config.run) from exc
    log_renderable(log, render_config_panel(rendered_config), "Resolved config:")
    for logger in loggers:
        logger.log_artifact(config_path, kind=ArtifactKind.CONFIG)


def _read_metrics(trainer: lightning.Trainer) -> dict[str, float]:
    return {
        name: float(value.detach().cpu().item()) if isinstance(value, Tensor) else float(value)
        for name, value in trainer.callback_metrics.items()
    }


def _log_summary(
    metrics: Mapping[str, float],
    *,
    stage: Stage,
    module: TrainingModule,
    loggers: Sequence[TrackerLogger],
) -> None:
    """Select finite headline metrics for ``stage``, strip its prefix, round to 3 significant digits, and log them."""
    prefix = f"{stage}/"
    hidden_keys = module.hidden_metric_keys()
    summary: dict[str, float] = {}
    for key in sorted(metrics):
        if key in hidden_keys or not key.startswith(prefix):
            continue
        value = float(metrics[key])
        if not math.isfinite(value):
            continue
        rounded = float(f"{value:.3g}")
        summary[key.removeprefix(prefix)] = 0.0 if rounded == 0.0 else rounded
    if not summary:
        return
    log.info("Logged %d summary metrics (%s)", len(summary), stage)
    for logger in loggers:
        logger.log_summary(summary)


def _write_export(
    config: ExperimentConfig,
    built: BuiltExperiment | BuiltExport,
    *,
    destination: Path,
    checkpoint: Path | None = None,
) -> ExportManifest:
    if checkpoint is not None:
        validate_checkpoint_collision(checkpoint, built.exporters, destination)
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


def _upload_export(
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
