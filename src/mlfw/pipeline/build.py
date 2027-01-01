"""Explicit construction of an experiment from validated configuration."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import lightning
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.profilers import Profiler
from torch.utils.data import DataLoader

from mlfw.config import ExperimentConfig, instantiate, validate_experiment_components
from mlfw.core import Category, ComponentCatalog, ConfigError, ExperimentTracker, Stage
from mlfw.data import PreparedData, collate_batch
from mlfw.data.registry import TARGET_PARAMS
from mlfw.export import Exporter
from mlfw.models import Adapter, Model, enable_channels_last, load_weights
from mlfw.models.registry import ADAPTER_PARAMS, HEAD_PARAMS, PROJECTION_PARAMS
from mlfw.models.weights import read_state_dict
from mlfw.pipeline.bootstrap import load_builtin_packages
from mlfw.pipeline.callbacks import build_callbacks, validate_callbacks
from mlfw.pipeline.data import build_batch_transform, build_data
from mlfw.pipeline.distillation import build_distillation, validate_distillation
from mlfw.pipeline.export import build_exporters, check_export_runtime, select_eval_dataset, validate_exports
from mlfw.pipeline.models import attach_adapter, build_model
from mlfw.pipeline.optimization import (
    build_optimization,
    missing_scheduler_params,
    resolve_scheduler,
    validate_scheduler,
)
from mlfw.pipeline.tasks import build_task_shell, build_tasks, validate_head_loss_pairs
from mlfw.pipeline.trainer import build_profiler
from mlfw.tasks import Task
from mlfw.tasks.registry import TASK_PARAMS
from mlfw.training import TrainingData, TrainingModule
from mlfw.training.registry import OPTIMIZER_PARAMS, SCHEDULER_PARAMS

# Assembly supplies these arguments even for dotted targets with no registry entries.
FRAMEWORK_KWARGS: Mapping[str, tuple[str, ...]] = {
    Category.TARGETS: TARGET_PARAMS,
    Category.TASKS: TASK_PARAMS,
    Category.ADAPTERS: ADAPTER_PARAMS,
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
        Category.ADAPTERS,
        Category.PROJECTIONS,
        Category.HEADS,
        Category.TASKS,
        Category.EXPORT,
    }
)
_TEST_CATEGORIES = frozenset(
    {
        Category.SOURCES,
        Category.SPLITS,
        Category.INPUTS,
        Category.TARGETS,
        Category.TRANSFORMS,
        Category.MODELS,
        Category.ADAPTERS,
        Category.PROJECTIONS,
        Category.HEADS,
        Category.TASKS,
        Category.LOSSES,
        Category.METRICS,
        Category.TRACKING,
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
    adapter: Adapter | None = None
    profiler: Profiler | None = None


@dataclass(frozen=True, slots=True)
class BuiltExport:
    """Minimal inference assembly needed to load a checkpoint and run exporters."""

    model: Model
    tasks: dict[str, Task]
    prepared: PreparedData
    exporters: dict[str, Exporter]
    adapter: Adapter | None = None


@dataclass(frozen=True, slots=True)
class BuiltTest:
    """Minimal assembly needed to load a checkpoint and evaluate the test split."""

    data: TrainingData
    training_module: TrainingModule
    model: Model
    trackers: dict[str, ExperimentTracker]
    adapter: Adapter | None = None


def validate_experiment(config: ExperimentConfig, *, catalog: ComponentCatalog | None = None) -> ComponentCatalog:
    """Check declarations and constructor signatures and return the catalog used for assembly.

    Validation does not read data or construct a model.
    """
    _validate_training_precision(config)
    if (config.run.checkpoint is not None or config.run.resume is not None) and config.model.extra_kwargs().get(
        "checkpoint_path"
    ) is not None:
        raise ConfigError("Specify either run.checkpoint/run.resume or model.checkpoint_path, not both.")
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
    validate_distillation(config, catalog)
    validate_callbacks(config, catalog)
    validate_exports(config, catalog)
    if scheduler_target is not None:
        validate_scheduler(config, scheduler_target)
    _validate_constructor_options("data.loader", DataLoader, config.data.loader.dataloader_kwargs())
    _validate_constructor_options("training", lightning.Trainer, config.training.trainer_kwargs())
    build_profiler(config)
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


def validate_test(config: ExperimentConfig, *, catalog: ComponentCatalog | None = None) -> ComponentCatalog:
    """Validate only the components needed for standalone checkpoint evaluation."""
    _validate_training_precision(config)
    if catalog is None:
        catalog = load_builtin_packages()
    validate_experiment_components(
        config,
        catalog,
        injected_by_category=FRAMEWORK_KWARGS,
        categories=_TEST_CATEGORIES,
    )
    _validate_constructor_options("data.loader", DataLoader, config.data.loader.dataloader_kwargs())
    _validate_constructor_options("training", lightning.Trainer, config.training.trainer_kwargs())
    build_profiler(config)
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
    check_export_runtime(exporters)
    prepared, grouping = build_data(config, catalog)
    active_stages = (Stage.TRAIN, Stage.VAL, Stage.TEST) if config.run.test else (Stage.TRAIN, Stage.VAL)
    built_tasks = build_tasks(config, catalog, prepared=prepared, grouping=grouping, active_stages=active_stages)
    batch_transform, batch_transform_until_epoch = build_batch_transform(
        config, catalog, prepared=prepared, tasks=built_tasks.tasks_with_loss, grouping=grouping
    )
    data = TrainingData(
        prepared.datasets,
        info=prepared.info,
        train_sampler=prepared.train_sampler,
        batch_transform=batch_transform,
        batch_transform_until_epoch=batch_transform_until_epoch,
        **config.data.loader.dataloader_kwargs(),
    )
    load_initial_weights = config.run.resume is None and (
        config.run.checkpoint is None
        or any(path.split(".", 1)[0] not in ("heads", "decoder", "projection") for path in config.run.allow_missing)
    )
    model = build_model(
        config,
        catalog,
        available_inputs=data.dataset_info.inputs,
        example_inputs=data.example_inputs,
        task_outputs=built_tasks.outputs,
        grouping=grouping,
        load_initial_weights=load_initial_weights,
    )
    validate_head_loss_pairs(model, built_tasks.tasks_with_loss)
    checkpoint_has_adapter = (
        config.run.checkpoint is not None
        and config.model.adapter is not None
        and any(".base_layer." in key for key in read_state_dict(config.run.checkpoint))
    )
    adapter: Adapter | None = None
    if checkpoint_has_adapter:
        adapter = attach_adapter(config.model.adapter, catalog, model)
    if config.run.checkpoint is not None:
        for path in config.run.allow_missing:
            try:
                model.get_submodule(path)
            except AttributeError as exc:
                available = [name for name, _ in model.named_children()]
                raise ConfigError(
                    f"run.allow_missing: unknown module path '{path}'. Available top-level modules: {available}.",
                ) from exc
        load_weights(model, config.run.checkpoint, allow_missing_prefixes=config.run.allow_missing)
    if not checkpoint_has_adapter:
        adapter = attach_adapter(config.model.adapter, catalog, model)
    if adapter is not None and config.export:
        adapter.validate_mergeable()
    if config.training.channels_last:
        enable_channels_last(model)
    if config.training.compile:
        model.compile()
    distillation = build_distillation(
        config, catalog, model=model, tasks=built_tasks.tasks, data=data, grouping=grouping
    )
    optimizer_factory, scheduler_factory = build_optimization(config, catalog)

    training_module = TrainingModule(
        model=model,
        tasks=built_tasks.tasks_with_loss,
        distillation=distillation,
        metrics=built_tasks.metrics,
        optimizer_factory=optimizer_factory,
        scheduler_factory=scheduler_factory,
        train_metrics=config.training.train_metrics,
    )
    has_test = config.run.test and prepared.info.split_sizes.get(Stage.TEST, 0) > 0
    tasks_without_loss = tuple(name for name in built_tasks.tasks if name not in built_tasks.tasks_with_loss)
    distilled_tasks = (
        {term.student.task for term in config.distillation.terms.values() if term.student.task is not None}
        if config.distillation is not None
        else set()
    )
    carryover_tasks = tuple(name for name in tasks_without_loss if name not in distilled_tasks)
    return BuiltExperiment(
        data=data,
        training_module=training_module,
        model=model,
        tasks=built_tasks.tasks,
        callbacks=build_callbacks(
            config,
            catalog,
            model=model,
            tasks=built_tasks.tasks,
            has_test=has_test,
            tasks_without_loss=tasks_without_loss,
            carryover_tasks=carryover_tasks,
            adapter=adapter,
            trackers=trackers,
            prepared=prepared,
        ),
        trackers=trackers,
        exporters=exporters,
        prepared=prepared,
        adapter=adapter,
        profiler=build_profiler(config),
    )


def build_export(config: ExperimentConfig, *, catalog: ComponentCatalog | None = None) -> BuiltExport:
    """Assemble only the model, tasks, data, and exporters needed for standalone checkpoint export.

    Skips training-only components (trackers, losses, metrics, optimizers, callbacks) and bypasses
    backbone warm-start weights because the complete model state is about to be restored strictly.
    """
    catalog = validate_export(config, catalog=catalog)
    exporters = build_exporters(config, catalog)
    check_export_runtime(exporters)
    prepared, grouping = build_data(config, catalog, for_training=False)
    tasks = {
        task_name: build_task_shell(
            task_name, task_config, catalog, target_info=prepared.info.targets.get(task_name), grouping=grouping
        )
        for task_name, task_config in config.tasks.items()
    }
    task_outputs = {name: task.output_info for name, task in tasks.items()}
    model = build_model(
        config,
        catalog,
        available_inputs=prepared.info.inputs,
        example_inputs=lambda: collate_batch([select_eval_dataset(prepared.datasets)[0]]).inputs,
        task_outputs=task_outputs,
        grouping=grouping,
        load_initial_weights=False,
    )
    adapter = attach_adapter(config.model.adapter, catalog, model)
    return BuiltExport(model=model, tasks=tasks, prepared=prepared, exporters=exporters, adapter=adapter)


def build_test(config: ExperimentConfig, *, catalog: ComponentCatalog | None = None) -> BuiltTest:
    """Assemble only the data, model, tasks, metrics, and trackers needed for standalone test evaluation."""
    catalog = validate_test(config, catalog=catalog)
    return assemble_test(config, catalog)


def assemble_test(config: ExperimentConfig, catalog: ComponentCatalog) -> BuiltTest:
    """Build test evaluation components after declaration validation and seeding."""
    trackers = _build_trackers(config, catalog)
    prepared, grouping = build_data(config, catalog, for_training=False)
    if prepared.info.split_sizes.get(Stage.TEST, 0) <= 0:
        raise ConfigError("Test evaluation requires a non-empty 'test' split.")
    built_tasks = build_tasks(config, catalog, prepared=prepared, grouping=grouping, active_stages=(Stage.TEST,))
    if not built_tasks.tasks_with_loss:
        raise ConfigError("Test evaluation requires at least one task with a loss or metrics.")
    data = TrainingData(prepared.datasets, info=prepared.info, **config.data.loader.dataloader_kwargs())
    model = build_model(
        config,
        catalog,
        available_inputs=data.dataset_info.inputs,
        example_inputs=data.example_inputs,
        task_outputs=built_tasks.outputs,
        grouping=grouping,
        load_initial_weights=False,
    )
    validate_head_loss_pairs(model, built_tasks.tasks_with_loss)
    adapter = attach_adapter(config.model.adapter, catalog, model)
    if config.training.channels_last:
        enable_channels_last(model)
    training_module = TrainingModule(
        model=model,
        tasks=built_tasks.tasks_with_loss,
        metrics=built_tasks.metrics,
        optimizer_factory=None,
    )
    return BuiltTest(data=data, training_module=training_module, model=model, trackers=trackers, adapter=adapter)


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
