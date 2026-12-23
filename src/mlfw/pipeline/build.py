"""Explicit construction of an experiment from validated configuration."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import lightning
from lightning.pytorch.callbacks import Callback
from torch.utils.data import DataLoader

from mlfw.config import ExperimentConfig, instantiate, validate_experiment_components
from mlfw.core import Category, ComponentCatalog, ConfigError, ExperimentTracker, Stage
from mlfw.data import PreparedData, TableDataset, collate_batch
from mlfw.data.registry import TARGET_PARAMS
from mlfw.export import Exporter
from mlfw.models import Model
from mlfw.models.registry import HEAD_PARAMS, PROJECTION_PARAMS
from mlfw.pipeline.bootstrap import load_builtin_packages
from mlfw.pipeline.callbacks import build_callbacks, validate_callbacks
from mlfw.pipeline.data import build_batch_transform, build_data
from mlfw.pipeline.export import build_exporters, select_eval_dataset, validate_exports
from mlfw.pipeline.models import build_model
from mlfw.pipeline.optimization import (
    build_optimization,
    missing_scheduler_params,
    resolve_scheduler,
    validate_scheduler,
)
from mlfw.pipeline.tasks import build_task_shell, build_tasks, validate_head_loss_pairs
from mlfw.tasks import Task
from mlfw.tasks.registry import TASK_PARAMS
from mlfw.training import TrainingData, TrainingModule
from mlfw.training.registry import OPTIMIZER_PARAMS, SCHEDULER_PARAMS

# Assembly supplies these arguments even for dotted targets with no registry entries.
FRAMEWORK_KWARGS: Mapping[str, tuple[str, ...]] = {
    Category.TARGETS: TARGET_PARAMS,
    Category.TASKS: TASK_PARAMS,
    Category.HEADS: HEAD_PARAMS,
    Category.PROJECTIONS: PROJECTION_PARAMS,
    Category.OPTIMIZERS: OPTIMIZER_PARAMS,
    Category.SCHEDULERS: SCHEDULER_PARAMS,
}

_EXPORT_CATEGORIES = frozenset(
    {
        Category.SOURCES,
        Category.SPLITS,
        Category.INPUTS,
        Category.TARGETS,
        Category.TRANSFORMS,
        Category.MODELS,
        Category.PROJECTIONS,
        Category.HEADS,
        Category.TASKS,
        Category.EXPORT,
    }
)
_UNSUPPORTED_PRECISIONS = frozenset({"16-true", "bf16-true", "64-true", "64", 64})


@dataclass(frozen=True, slots=True)
class BuiltExperiment:
    """Concrete objects assembled for one experiment run."""

    data: TrainingData
    training_module: TrainingModule
    model: Model
    tasks: dict[str, Task]
    callbacks: list[Callback]
    trackers: dict[str, ExperimentTracker]
    exporters: dict[str, Exporter]
    prepared: PreparedData


@dataclass(frozen=True, slots=True)
class BuiltExport:
    """Minimal inference assembly needed to load a checkpoint and run exporters."""

    model: Model
    tasks: dict[str, Task]
    prepared: PreparedData
    exporters: dict[str, Exporter]


def validate_experiment(config: ExperimentConfig, *, catalog: ComponentCatalog | None = None) -> ComponentCatalog:
    """Check declarations and constructor signatures and return the catalog used for assembly.

    Validation does not read data or construct a model.
    """
    _validate_training_precision(config)
    if catalog is None:
        catalog = load_builtin_packages()
    scheduler_target = (
        resolve_scheduler(config.training.scheduler, catalog) if config.training.scheduler is not None else None
    )
    injected = dict(FRAMEWORK_KWARGS)
    if config.training.scheduler is not None and scheduler_target is not None:
        derived = missing_scheduler_params(scheduler_target, config.training.scheduler.extra_kwargs())
        if derived:
            injected[Category.SCHEDULERS] = (*SCHEDULER_PARAMS, *derived)
    validate_experiment_components(config, catalog, injected_by_category=injected)
    validate_callbacks(config, catalog)
    validate_exports(config, catalog)
    if scheduler_target is not None:
        validate_scheduler(config, scheduler_target)
    _validate_constructor_options("data.loader", DataLoader, config.data.loader.dataloader_kwargs())
    _validate_constructor_options("training", lightning.Trainer, config.training.trainer_kwargs())
    return catalog


def validate_export(config: ExperimentConfig, *, catalog: ComponentCatalog | None = None) -> ComponentCatalog:
    """Validate only the components needed for standalone checkpoint export."""
    if catalog is None:
        catalog = load_builtin_packages()
    validate_experiment_components(
        config,
        catalog,
        injected_by_category=FRAMEWORK_KWARGS,
        categories=_EXPORT_CATEGORIES,
    )
    validate_exports(config, catalog)
    return catalog


def build_experiment(config: ExperimentConfig, *, catalog: ComponentCatalog | None = None) -> BuiltExperiment:
    """Assemble an experiment using the supplied catalog or the process defaults.

    An explicit catalog must already contain all registrations the experiment needs.
    """
    catalog = validate_experiment(config, catalog=catalog)
    return assemble_experiment(config, catalog)


def assemble_experiment(config: ExperimentConfig, catalog: ComponentCatalog) -> BuiltExperiment:
    """Build experiment components after declaration validation and any run-specific seeding."""
    trackers = _build_trackers(config, catalog)
    exporters = build_exporters(config, catalog)
    prepared, grouping = build_data(config, catalog)
    tasks, task_outputs, metrics = build_tasks(config, catalog, prepared=prepared, grouping=grouping)
    batch_transform, batch_transform_until_epoch = build_batch_transform(
        config, catalog, prepared=prepared, tasks=tasks, grouping=grouping
    )
    data = TrainingData(
        prepared.datasets,
        info=prepared.info,
        train_sampler=prepared.train_sampler,
        batch_transform=batch_transform,
        batch_transform_until_epoch=batch_transform_until_epoch,
        **config.data.loader.dataloader_kwargs(),
    )
    model = build_model(
        config,
        catalog,
        available_inputs=data.dataset_info.inputs,
        example_inputs=data.example_inputs,
        task_outputs=task_outputs,
        grouping=grouping,
    )
    validate_head_loss_pairs(model, tasks)
    optimizer_factory, scheduler_factory = build_optimization(config, catalog)

    training_module = TrainingModule(
        model=model,
        tasks=tasks,
        metrics=metrics,
        optimizer_factory=optimizer_factory,
        scheduler_factory=scheduler_factory,
    )
    has_test = prepared.info.split_sizes.get(Stage.TEST, 0) > 0
    return BuiltExperiment(
        data=data,
        training_module=training_module,
        model=model,
        tasks=tasks,
        callbacks=build_callbacks(config, catalog, model=model, tasks=tasks, has_test=has_test),
        trackers=trackers,
        exporters=exporters,
        prepared=prepared,
    )


def build_export(config: ExperimentConfig, *, catalog: ComponentCatalog | None = None) -> BuiltExport:
    """Assemble only the model, tasks, data, and exporters needed for standalone checkpoint export.

    Skips training-only components (trackers, losses, metrics, optimizers, callbacks) and bypasses
    backbone warm-start weights because the complete model state is about to be restored strictly.
    """
    catalog = validate_export(config, catalog=catalog)
    exporters = build_exporters(config, catalog)
    prepared, grouping = build_data(config, catalog, for_training=False)
    tasks = {
        task_name: build_task_shell(task_name, task_config, catalog, prepared=prepared, grouping=grouping)
        for task_name, task_config in config.tasks.items()
    }
    task_outputs = {name: task.output_info for name, task in tasks.items()}
    model = build_model(
        config,
        catalog,
        available_inputs=prepared.info.inputs,
        example_inputs=lambda: _probe_inputs_from_datasets(prepared.datasets),
        task_outputs=task_outputs,
        grouping=grouping,
        load_initial_weights=False,
    )
    return BuiltExport(model=model, tasks=tasks, prepared=prepared, exporters=exporters)


def _validate_training_precision(config: ExperimentConfig) -> None:
    precision = config.training.extra_kwargs().get("precision")
    if not isinstance(precision, bool) and precision in _UNSUPPORTED_PRECISIONS:
        raise ConfigError(
            f"training.precision={precision!r} is not supported; "
            "use mixed precision ('16-mixed' or 'bf16-mixed') or '32-true'.",
        )


def _validate_constructor_options(section: str, constructor: Callable[..., Any], options: Mapping[str, Any]) -> None:
    signature = inspect.signature(constructor)
    for key, value in options.items():
        try:
            signature.bind_partial(**{key: value})
        except TypeError as exc:
            raise ConfigError(f"{section}.{key} is not a valid {constructor.__name__} option.") from exc


def _build_trackers(config: ExperimentConfig, catalog: ComponentCatalog) -> dict[str, ExperimentTracker]:
    trackers = {}
    registry = catalog.lookup(Category.TRACKING)
    for name, tracker_config in config.tracking.items():
        try:
            tracker = instantiate(tracker_config, registry)
        except ConfigError as exc:
            raise ConfigError(f"tracking.{name}: {exc}") from exc
        if not isinstance(tracker, ExperimentTracker):
            raise ConfigError(f"tracking.{name} must build an ExperimentTracker, got {type(tracker).__name__}.")
        trackers[name] = tracker
    return trackers


def _probe_inputs_from_datasets(datasets: Mapping[str, TableDataset]) -> Mapping[str, Any]:
    return collate_batch([select_eval_dataset(datasets)[0]]).inputs
