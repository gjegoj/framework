"""Explicit construction of an experiment from validated configuration."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping, Sequence, Sized
from dataclasses import dataclass
from typing import Any

import lightning
import torch
from lightning.pytorch.callbacks import (
    Callback,
    EMAWeightAveraging,
    LearningRateMonitor,
    ModelCheckpoint,
    ModelSummary,
    ProgressBar,
    WeightAveraging,
)
from torch import nn
from torch.utils.data import DataLoader

from mlfw.callbacks import Anneal, Freeze
from mlfw.callbacks._schedule import resolve_epoch_threshold
from mlfw.config import (
    ComponentConfig,
    ExperimentConfig,
    LossTermConfig,
    MetricConfig,
    TaskConfig,
    instantiate,
    resolve_callable,
    validate_experiment_components,
)
from mlfw.core import (
    BatchTransform,
    BatchTransformPipeline,
    Category,
    CheckpointWeights,
    ComponentCatalog,
    ConfigError,
    ExperimentTracker,
    FrameworkError,
    ImageTransformPipeline,
    InputInfo,
    Layout,
    Modality,
    Registry,
    SampleTransform,
    Stage,
    TargetInfo,
    TensorInfo,
)
from mlfw.data import PreparedData, TableDataset, collate_batch, prepare_table_data
from mlfw.data.registry import TARGET_PARAMS
from mlfw.export import Exporter
from mlfw.losses import CompositeLoss, iter_loss_terms
from mlfw.metrics.results import is_native_plot, validate_curve_options
from mlfw.models import FeatureKey, Head, ImageModel, Model
from mlfw.models.registry import HEAD_PARAMS, PROJECTION_PARAMS
from mlfw.pipeline.bootstrap import load_builtin_packages
from mlfw.pipeline.export import build_exporters, resolve_task_export, select_eval_dataset, validate_exports
from mlfw.pipeline.optimization import (
    build_optimization,
    missing_scheduler_params,
    resolve_scheduler,
    validate_scheduler,
)
from mlfw.tasks import Task
from mlfw.tasks.registry import TASK_PARAMS
from mlfw.training import TrainingData, TrainingModule
from mlfw.training.registry import OPTIMIZER_PARAMS, SCHEDULER_PARAMS
from mlfw.transforms import is_sample_only_transform, validate_named_images

# Assembly supplies these arguments even for dotted targets with no registry entries.
FRAMEWORK_KWARGS: Mapping[str, tuple[str, ...]] = {
    Category.TARGETS: TARGET_PARAMS,
    Category.TASKS: TASK_PARAMS,
    Category.HEADS: HEAD_PARAMS,
    Category.PROJECTIONS: PROJECTION_PARAMS,
    Category.OPTIMIZERS: OPTIMIZER_PARAMS,
    Category.SCHEDULERS: SCHEDULER_PARAMS,
}


def _validate_callbacks(config: ExperimentConfig, catalog: ComponentCatalog) -> None:
    explicit_progress_bar = config.training.extra_kwargs().get("enable_progress_bar")
    if config.tracking and explicit_progress_bar is not False:
        return
    callback_registry = catalog.lookup(Category.CALLBACKS)
    for name, callback in config.callbacks.items():
        callback_target = resolve_callable(callback, callback_registry)
        if not isinstance(callback_target, type):
            continue
        if not config.tracking and issubclass(callback_target, LearningRateMonitor):
            raise ConfigError(
                f"callbacks.{name} ({callback.target}) requires tracking. Configure a tracker or remove it."
            )
        if explicit_progress_bar is False and issubclass(callback_target, ProgressBar):
            raise ConfigError(
                f"callbacks.{name} conflicts with training.enable_progress_bar=False. "
                "Remove the callback or enable the progress bar.",
            )


@dataclass(slots=True)
class BuiltExperiment:
    """Concrete objects assembled for one experiment run."""

    data: TrainingData
    training_module: TrainingModule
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


def _reject_unsupported(config: ExperimentConfig) -> None:
    precision = config.training.extra_kwargs().get("precision")
    if not isinstance(precision, bool) and precision in {"16-true", "bf16-true", "64-true", "64", 64}:
        raise ConfigError(
            f"training.precision={precision!r} is not supported; "
            "use mixed precision ('16-mixed' or 'bf16-mixed') or '32-true'.",
        )


def validate_experiment(config: ExperimentConfig, *, catalog: ComponentCatalog | None = None) -> ComponentCatalog:
    """Check declarations and constructor signatures and return the catalog used for assembly.

    Validation does not read data or construct a model.
    """
    _reject_unsupported(config)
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
    _validate_callbacks(config, catalog)
    validate_exports(config, catalog)
    if scheduler_target is not None:
        validate_scheduler(config, scheduler_target)
    for section, constructor, options in (
        ("data.loader", DataLoader, config.data.loader.dataloader_kwargs()),
        ("training", lightning.Trainer, config.training.trainer_kwargs()),
    ):
        signature = inspect.signature(constructor)
        for key, value in options.items():
            try:
                signature.bind_partial(**{key: value})
            except TypeError as exc:
                raise ConfigError(f"{section}.{key} is not a valid {constructor.__name__} option.") from exc
    return catalog


def _build_transforms(config: ExperimentConfig, catalog: ComponentCatalog) -> dict[str, list[SampleTransform]]:
    registry = catalog.lookup(Category.TRANSFORMS)
    transforms: dict[str, list[SampleTransform]] = {}
    for stage in Stage:
        declared = getattr(config.transforms, stage)
        if declared is None:
            continue
        items = (declared,) if isinstance(declared, ComponentConfig) else declared
        steps = [instantiate(item, registry) for item in items]
        if config.model.grouped_inputs is not None:
            steps.append(validate_named_images)
        transforms[stage] = steps
    return transforms


def _resolve_image_views(prepared: PreparedData, grouped_inputs: Sequence[str] | None) -> int:
    """Check declared image coverage and draw counts across active splits without sampling."""
    expected = set(grouped_inputs or ())
    views = None
    for split, dataset in prepared.datasets.items():
        steps = dataset.transforms
        pipelines = [step for step in steps if isinstance(step, ImageTransformPipeline)]
        if expected:
            if any(pipeline.views != 1 for pipeline in pipelines):
                raise ConfigError(f"transforms.{split} requires views=1 for named images.")
            covered = {key for pipeline in pipelines for key in pipeline.inputs or ()}
            if covered != expected:
                raise ConfigError(
                    f"transforms.{split} does not match model.inputs: "
                    f"missing {sorted(expected - covered)}, unknown {sorted(covered - expected)}."
                )
            continue
        count = max((pipeline.views for pipeline in pipelines), default=1)
        if count > 1 and len(steps) != 1:
            raise ConfigError(f"transforms.{split} requires a single pipeline for repeated views.")
        if views is not None and count != views:
            raise ConfigError(f"transforms.{split} has views={count}, expected views={views} on all splits.")
        views = count
    return views or 1


def _build_data(
    config: ExperimentConfig,
    catalog: ComponentCatalog,
    *,
    for_training: bool = True,
) -> tuple[PreparedData, int]:
    source = instantiate(config.data.source, catalog.lookup(Category.SOURCES))
    input_registry = catalog.lookup(Category.INPUTS)
    inputs = {name: instantiate(encoder, input_registry) for name, encoder in config.data.inputs.items()}
    aux = {name: instantiate(encoder, input_registry) for name, encoder in config.data.aux.items()}
    targets = {
        name: instantiate(task.target_encoder, catalog.lookup(Category.TARGETS), name=name)
        for name, task in config.tasks.items()
        if task.target_encoder is not None
    }
    split = instantiate(config.data.split, catalog.lookup(Category.SPLITS)) if config.data.split is not None else None
    sampler = (
        instantiate(config.data.loader.sampler, catalog.lookup(Category.SAMPLERS))
        if for_training and config.data.loader.sampler is not None
        else None
    )

    prepared = prepare_table_data(
        source,
        inputs=inputs,
        targets=targets,
        aux=aux,
        split=split,
        transforms=_build_transforms(config, catalog),
        sampler=sampler,
        max_samples=config.data.max_samples,
    )
    names = config.model.grouped_inputs
    images = {key for key, info in prepared.info.inputs.items() if info.modality == Modality.IMAGE}
    if names is not None and set(names) != images:
        raise ConfigError(f"model.inputs must match the image inputs {sorted(images)}, got {list(names)}.")
    views = _resolve_image_views(prepared, names)
    if names is not None or views > 1:
        if aux or images != inputs.keys():
            raise ConfigError("Grouped tasks require image inputs only and do not support data.aux.")
        if names is None and len(inputs) != 1:
            raise ConfigError("Repeated views require one image input. Use model.inputs for named images.")
        if len(config.tasks) != 1:
            raise ConfigError("Grouped image experiments require exactly one task.")
        if for_training:
            loader = config.data.loader
            draws = prepared.train_sampler if prepared.train_sampler is not None else prepared.datasets[Stage.TRAIN]
            minimum = loader.batch_size if loader.drop_last else 1
            if isinstance(draws, Sized) and len(draws) < minimum:
                raise ConfigError(
                    f"Training loader is empty with {len(draws)} draws and batch_size={loader.batch_size}."
                )
    return prepared, views


def _validate_in_batch_negatives(config: ExperimentConfig, prepared: PreparedData) -> None:
    if prepared.train_sampler is not None:
        raise ConfigError("In-batch negatives are incompatible with a custom sampler.")
    loader = config.data.loader
    batch_size = loader.batch_size
    if batch_size < 2:
        raise ConfigError("In-batch negatives require batch_size >= 2.")
    for split, rows in prepared.info.split_sizes.items():
        if rows < 2 or ((split != Stage.TRAIN or not loader.drop_last) and rows % batch_size == 1):
            raise ConfigError(
                f"Split '{split}' leaves a singleton batch with {rows} rows and batch_size={batch_size}. "
                "Change the split or batch size, or use drop_last for training."
            )


def _task_context(config: ComponentConfig, context: Mapping[str, Any], path: str) -> dict[str, Any]:
    """Allow explicit loss and metric arguments when they match the task's values."""
    params = config.extra_kwargs()
    for key, value in params.items():
        if key in context and value != context[key]:
            raise ConfigError(f"{path}.{key}={value!r} disagrees with task context ({context[key]!r}).")
    return {key: value for key, value in context.items() if key not in params}


def _instantiate_task_module(
    config: ComponentConfig,
    registry: Registry[Any],
    *,
    path: str,
    context: Mapping[str, Any],
    **required: Any,
) -> nn.Module:
    """Build a loss or metric and report constructor errors at its declaration."""
    try:
        built = instantiate(config, registry, context=context, **required)
    except ConfigError as exc:
        raise ConfigError(f"{path} ({config.target}): {exc}") from exc
    except FrameworkError:
        raise
    except ValueError as exc:
        raise ConfigError(f"{path} ({config.target}): {exc}") from exc
    if not isinstance(built, nn.Module):
        raise ConfigError(f"{path} must build a torch.nn.Module.")
    return built


def _build_task_loss(
    declared: ComponentConfig | dict[str, LossTermConfig],
    catalog: ComponentCatalog,
    *,
    task_name: str,
    loss_kwargs: Mapping[str, Any],
) -> nn.Module:
    path = f"tasks.{task_name}.loss"
    registry = catalog.lookup(Category.LOSSES)

    def build_loss(config: ComponentConfig, path: str) -> nn.Module:
        context = _task_context(config, loss_kwargs, path)
        return _instantiate_task_module(config, registry, path=path, context=context)

    if isinstance(declared, ComponentConfig):
        return build_loss(declared, path)
    children = {name: build_loss(term, f"{path}.{name}") for name, term in declared.items()}
    weights = {term_name: term_config.loss_weight for term_name, term_config in declared.items()}
    return CompositeLoss(losses=children, weights=weights)


def _build_task_metrics(
    declared: Mapping[str, MetricConfig],
    *,
    task: Task,
    catalog: ComponentCatalog,
    tracking: bool,
) -> dict[str | None, dict[str, Any]]:
    metric_registry = catalog.lookup(Category.METRICS)
    kwargs_by_view: dict[str | None, dict[str, Any]] = {}
    built: dict[str | None, dict[str, Any]] = {}
    for metric_name, metric_config in declared.items():
        view = metric_config.view
        if view not in kwargs_by_view:
            kwargs_by_view[view] = task.metric_kwargs(view=view)
        path = f"tasks.{task.name}.metrics.{metric_name}"
        context = _task_context(metric_config, kwargs_by_view[view], path)
        # A metric may omit dimension hints, but must handle every ignored target it receives.
        ignore_index = context.pop("ignore_index", None)
        required = {} if ignore_index is None else {"ignore_index": ignore_index}
        metric = _instantiate_task_module(metric_config, metric_registry, path=path, context=context, **required)
        if not tracking and is_native_plot(metric):
            raise ConfigError(f"{path} requires tracking. Configure a tracker or choose a scalar metric.")
        validate_curve_options(metric, path=path)
        built.setdefault(view, {})[metric_name] = metric
    return built


def _instantiate_task(task_config: TaskConfig, catalog: ComponentCatalog, target_info: TargetInfo) -> Task:
    """Check that the task preserves its configured name, supervision and weight."""
    task_name = target_info.name
    task = instantiate(
        task_config, catalog.lookup(Category.TASKS), target_info=target_info, context={"weight": task_config.weight}
    )
    if not isinstance(task, Task):
        raise ConfigError(f"Task '{task_name}' must build an mlfw.tasks.Task.")
    if task.name != task_name:
        raise ConfigError(f"Task '{task_name}' was constructed with a different name '{task.name}'.")
    if task.target_info != target_info:
        raise ConfigError(f"Task '{task_name}' must preserve the metadata supplied by target_encoder.")
    if task.weight != task_config.weight:
        raise ConfigError(f"Task '{task_name}' expected weight {task_config.weight}, got {task.weight}.")
    return task


def _build_task_shell(
    task_name: str,
    task_config: TaskConfig,
    catalog: ComponentCatalog,
    prepared: PreparedData,
    *,
    group_size: int,
    named: bool,
) -> Task:
    target_info = prepared.info.targets.get(task_name) or TargetInfo(task_name, has_target=False)
    task = _instantiate_task(task_config, catalog, target_info)
    if task_config.export is not None:
        # Factory targets are only known after construction; validate_exports covers classes earlier.
        resolve_task_export(task, task_config.export)
    task.resolve_inputs(group_size=group_size, named=named)
    return task


def _build_tasks(
    config: ExperimentConfig,
    catalog: ComponentCatalog,
    prepared: PreparedData,
    views: int,
) -> tuple[dict[str, Task], dict[str, TensorInfo], dict[str, dict[str | None, dict[str, Any]]]]:
    tasks: dict[str, Task] = {}
    task_outputs: dict[str, TensorInfo] = {}
    metrics: dict[str, dict[str | None, dict[str, Any]]] = {}
    names = config.model.grouped_inputs
    group_size = len(names) if names is not None else views

    for task_name, task_config in config.tasks.items():
        task = _build_task_shell(
            task_name, task_config, catalog, prepared, group_size=group_size, named=names is not None
        )
        if group_size > 1:
            if task_config.metrics:
                raise ConfigError(f"Task '{task_name}' does not support metrics. Monitor loss instead.")
            head = task_config.head
            if config.model.projection and head and head.source not in (None, FeatureKey.EMBEDDING):
                raise ConfigError(f"Task '{task_name}' must read 'embedding' when using model.projection.")
            if task_config.loss is None:
                raise ConfigError(f"Task '{task_name}' requires an explicit loss.")

        task_outputs[task_name] = task.output_info
        loss = None
        if task_config.loss is not None:
            loss = _build_task_loss(task_config.loss, catalog, task_name=task_name, loss_kwargs=task.loss_kwargs())
        task.set_loss(loss)
        task.lr = task_config.lr
        if getattr(task.loss, "uses_in_batch_negatives", False):
            _validate_in_batch_negatives(config, prepared)
        tasks[task_name] = task
        if task_config.metrics:
            metrics[task_name] = _build_task_metrics(
                task_config.metrics, task=task, catalog=catalog, tracking=bool(config.tracking)
            )

    return tasks, task_outputs, metrics


def _probe_feature_info(
    model: Model,
    example_inputs: Callable[[], Mapping[str, Any]],
    sources_to_probe: Mapping[str, str],
) -> dict[str, TensorInfo]:
    modes = {module: module.training for module in model.modules()}
    try:
        model.eval()
        with torch.no_grad():
            probed = model.forward_features(example_inputs())
    finally:
        for module, training in modes.items():
            module.training = training

    resolved: dict[str, TensorInfo] = {}
    for source, task_name in sources_to_probe.items():
        try:
            resolved[source] = model.infer_feature_info(source, probed[source])
        except ConfigError as exc:
            raise ConfigError(f"Task '{task_name}': {exc}") from exc
    return resolved


def _attach_heads(
    model: Model,
    config: ExperimentConfig,
    catalog: ComponentCatalog,
    example_inputs: Callable[[], Mapping[str, Any]],
    task_outputs: Mapping[str, TensorInfo],
) -> None:
    known: dict[str, TensorInfo | None] = dict(model.available_features)
    head_plans = []
    sources_to_probe: dict[str, str] = {}
    for task_name, output_info in task_outputs.items():
        head_config = config.tasks[task_name].head
        default_source = FeatureKey.DECODER if output_info.layout == Layout.SPATIAL else FeatureKey.EMBEDDING
        source = (head_config.source if head_config else None) or default_source
        if source not in known:
            available = sorted(map(str, known))
            raise ConfigError(f"Task '{task_name}' reads unknown feature '{source}'. Available: {available}.")
        provided = head_config.in_features if head_config else None
        if known[source] is None and provided is None:
            sources_to_probe.setdefault(source, task_name)
        head_plans.append((task_name, output_info, head_config, source, provided))

    if sources_to_probe:
        known.update(_probe_feature_info(model, example_inputs, sources_to_probe))

    for task_name, output_info, head_config, source, provided in head_plans:
        feature = known[source]
        if feature is not None and provided is not None and provided != feature.channels:
            raise ConfigError(
                f"Task '{task_name}' declares in_features={provided} for '{source}', "
                f"which has {feature.channels} channels."
            )
        in_features = feature.channels if feature is not None else provided
        if in_features is None:
            raise ConfigError(f"Task '{task_name}' requires explicit in_features for '{source}'.")
        if head_config is None:
            head = model.default_head(source, output_info, in_features)
        else:
            head = instantiate(
                head_config,
                catalog.lookup(Category.HEADS),
                in_features=in_features,
                out_features=output_info.channels,
            )
        if not isinstance(head, Head):
            raise ConfigError(f"Task '{task_name}' must build an mlfw.models.Head.")
        try:
            head.validate_layout(feature, output_info)
        except ConfigError as exc:
            raise ConfigError(f"Task '{task_name}', feature '{source}': {exc}") from exc
        model.add_head(
            task_name,
            source,
            head,
            features=head_config.features if head_config else None,
            in_features=in_features,
        )


def _build_model(
    config: ExperimentConfig,
    catalog: ComponentCatalog,
    *,
    available_inputs: Mapping[str, InputInfo],
    example_inputs: Callable[[], Mapping[str, Any]],
    task_outputs: Mapping[str, TensorInfo],
    views: int,
    load_initial_weights: bool = True,
) -> Model:
    model_registry = catalog.lookup(Category.MODELS)
    model_config: ComponentConfig = config.model
    if not load_initial_weights:
        target = resolve_callable(config.model, model_registry)
        overrides = getattr(target, "initial_weight_overrides", None)
        if isinstance(overrides, Mapping) and overrides:
            filtered = _filter_accepted_kwargs(target, overrides)
            if filtered:
                model_config = ComponentConfig.model_validate(
                    {"_target_": config.model.target, **config.model.extra_kwargs(), **filtered}
                )
    model: Model = instantiate(model_config, model_registry)
    if not isinstance(model, Model):
        raise ConfigError(f"model '{config.model.target}' must build an mlfw.models.Model.")
    if config.model.grouped_inputs is not None or views > 1:
        if not isinstance(model, ImageModel):
            raise ConfigError("Grouped inputs require an ImageModel.")
        model.resolve_inputs(available_inputs, config.model.inputs, views=views)
    else:
        model.resolve_inputs(available_inputs, config.model.inputs)

    projection = None
    if declared := config.model.projection:
        pooled = model.feature_info.get(FeatureKey.POOLED)
        if pooled is None or pooled.layout != Layout.GLOBAL:
            raise ConfigError("model.projection requires a global 'pooled' feature.")
        out_features = declared.extra_kwargs().get("out_features")
        if type(out_features) is not int or out_features < 1:
            raise ConfigError("model.projection.out_features must be a positive integer.")
        projection = instantiate(declared, catalog.lookup(Category.PROJECTIONS), in_features=pooled.channels)
    model.configure_features(config.model.features, projection)
    _attach_heads(model, config, catalog, example_inputs, task_outputs)
    return model


def _build_trackers(config: ExperimentConfig, catalog: ComponentCatalog) -> dict[str, ExperimentTracker]:
    trackers = {}
    registry = catalog.lookup(Category.TRACKING)
    for name, declared in config.tracking.items():
        try:
            tracker = instantiate(declared, registry)
        except ConfigError as exc:
            raise ConfigError(f"tracking.{name}: {exc}") from exc
        if not isinstance(tracker, ExperimentTracker):
            raise ConfigError(f"tracking.{name} must build an ExperimentTracker, got {type(tracker).__name__}.")
        trackers[name] = tracker
    return trackers


_SINGLETON_CALLBACKS: tuple[tuple[type[Callback], str], ...] = (
    (WeightAveraging, "weight averaging"),
    (ModelSummary, "model summary"),
    (ProgressBar, "progress bar"),
)


def _validate_freeze_overlap(name: str, callback: Freeze, model: Model, frozen_params: dict[int, str]) -> None:
    for target in callback.resolve_modules(model):
        for parameter in target.parameters():
            param_id = id(parameter)
            if (other := frozen_params.get(param_id)) is not None and other != name:
                raise ConfigError(f"callbacks.{name} overlaps with callbacks.{other} on shared model parameters.")
            frozen_params[param_id] = name


_MISSING = object()


def _require_nonnegative_anneal_range(callback: Anneal) -> None:
    if callback.start < 0.0 or callback.end < 0.0:
        raise ConfigError(
            f"Anneal: '{callback.task}.{callback.parameter}' requires nonnegative start/end, "
            f"got start={callback.start}, end={callback.end}.",
        )


def _resolve_anneal_target(
    callback: Anneal,
    tasks: Mapping[str, Task],
) -> tuple[Callable[[], float], Callable[[float], None]]:
    task = tasks.get(callback.task)
    if task is None:
        raise ConfigError(f"Anneal: unknown task '{callback.task}'. Available tasks: {sorted(tasks)}.")

    term, sep, attribute = callback.parameter.partition(".")
    if not sep:
        term, attribute = "", callback.parameter

    if not term and attribute == "weight":
        _require_nonnegative_anneal_range(callback)
        return (lambda: task.weight, task.set_weight)

    loss = task.require_loss()
    if isinstance(loss, CompositeLoss):
        if not term:
            raise ConfigError(
                f"Anneal: task '{callback.task}' uses a composite loss with terms {list(loss.losses)}; "
                f"specify '<term>.{attribute}' or '<term>.loss_weight'.",
            )
        if term not in loss.losses:
            raise ConfigError(
                f"Anneal: unknown loss term '{term}' on task '{callback.task}'. Available terms: {list(loss.losses)}.",
            )
        if attribute == "loss_weight":
            _require_nonnegative_anneal_range(callback)
            return (lambda: loss.weights[term], lambda value: loss.set_weight(term, value))
        target: nn.Module = loss.losses[term]
    else:
        if term:
            raise ConfigError(
                f"Anneal: task '{callback.task}' uses {type(loss).__name__} (not a composite loss), "
                f"so term '{term}' in '{callback.parameter}' is invalid.",
            )
        target = loss

    current = getattr(target, attribute, _MISSING)
    if current is _MISSING:
        raise ConfigError(
            f"Anneal: {type(target).__name__} on task '{callback.task}' has no public float parameter '{attribute}'.",
        )
    if type(current) is not float:
        raise ConfigError(
            f"Anneal: '{callback.task}.{callback.parameter}' on {type(target).__name__} must be a float attribute, "
            f"got {type(current).__name__} ({current!r}).",
        )
    return (lambda: float(getattr(target, attribute)), lambda value: setattr(target, attribute, value))


def _validate_anneal_callback(
    name: str,
    callback: Anneal,
    tasks: Mapping[str, Task],
    max_epochs: int,
    annealed_targets: dict[tuple[str, str], str],
) -> None:
    key = (callback.task, callback.parameter)
    if (other := annealed_targets.get(key)) is not None:
        raise ConfigError(
            f"callbacks.{name} conflicts with callbacks.{other}: both anneal '{callback.task}.{callback.parameter}'.",
        )
    annealed_targets[key] = name
    callback.attach_target(*_resolve_anneal_target(callback, tasks))
    callback.resolve_epoch_range(max_epochs)


def _validate_averaging_checkpoints(
    avg: tuple[str, Callback] | None,
    checkpoints: list[str],
    weights_only_checkpoints: list[str],
    *,
    has_test: bool,
) -> None:
    if avg is None:
        return
    avg_name, avg_cb = avg
    is_native_avg = type(avg_cb) in {WeightAveraging, EMAWeightAveraging}
    if not isinstance(avg_cb, CheckpointWeights) and weights_only_checkpoints:
        hint = (
            "Use '_target_: ema' instead."
            if is_native_avg
            else "Implement CheckpointWeights or set save_weights_only=False."
        )
        raise ConfigError(
            f"callbacks.{weights_only_checkpoints[0]} with save_weights_only=True skips callbacks.{avg_name} "
            f"(WeightAveraging.on_save_checkpoint) and would save raw non-averaged weights. {hint}",
        )
    if is_native_avg and has_test and checkpoints:
        raise ConfigError(
            f"callbacks.{avg_name} ({type(avg_cb).__name__}) overwrites loaded checkpoint weights with "
            "raw training weights during trainer.test(ckpt_path='best'). "
            "Use '_target_: ema' for EMA averaging.",
        )


def _build_callbacks(
    config: ExperimentConfig,
    catalog: ComponentCatalog,
    model: Model,
    tasks: Mapping[str, Task],
    *,
    has_test: bool,
) -> list[Callback]:
    registry = catalog.lookup(Category.CALLBACKS)
    built: list[Callback] = []
    seen_singletons: dict[type[Callback], tuple[str, Callback]] = {}
    frozen_params: dict[int, str] = {}
    annealed_targets: dict[tuple[str, str], str] = {}
    checkpoints: list[str] = []
    weights_only_checkpoints: list[str] = []
    explicit_progress_bar = config.training.extra_kwargs().get("enable_progress_bar")

    for name, declared in config.callbacks.items():
        callback = instantiate(declared, registry)
        if not isinstance(callback, Callback):
            raise ConfigError(
                f"callbacks.{name} ({declared.target}) must build a lightning Callback, got {type(callback).__name__}.",
            )
        for base, label in _SINGLETON_CALLBACKS:
            if isinstance(callback, base):
                if base in seen_singletons:
                    other = seen_singletons[base][0]
                    raise ConfigError(
                        f"callbacks.{name} conflicts with callbacks.{other}: "
                        f"only one {label} callback can be configured.",
                    )
                seen_singletons[base] = (name, callback)
        if isinstance(callback, ProgressBar) and explicit_progress_bar is False:
            raise ConfigError(
                f"callbacks.{name} conflicts with training.enable_progress_bar=False. "
                "Remove the callback or enable the progress bar.",
            )
        if isinstance(callback, ModelCheckpoint):
            checkpoints.append(name)
            if callback.save_weights_only:
                weights_only_checkpoints.append(name)
        if isinstance(callback, Freeze):
            _validate_freeze_overlap(name, callback, model, frozen_params)
        if isinstance(callback, Anneal):
            _validate_anneal_callback(name, callback, tasks, config.training.max_epochs, annealed_targets)
        built.append(callback)

    _validate_averaging_checkpoints(
        seen_singletons.get(WeightAveraging),
        checkpoints,
        weights_only_checkpoints,
        has_test=has_test,
    )

    # Run ModelSummary after other on_fit_start hooks (e.g. Freeze) so trainable parameter counts stay accurate.
    return [cb for cb in built if not isinstance(cb, ModelSummary)] + [
        cb for cb in built if isinstance(cb, ModelSummary)
    ]


def _build_batch_transform(
    config: ExperimentConfig,
    catalog: ComponentCatalog,
    prepared: PreparedData,
    tasks: Mapping[str, Task],
    views: int,
) -> tuple[BatchTransform | None, int | None]:
    declared = config.transforms.batch
    if declared is None:
        return None, None
    if config.model.grouped_inputs is not None or views > 1:
        raise ConfigError("transforms.batch is not supported with grouped or multi-view inputs.")

    transform = instantiate(declared, catalog.lookup(Category.TRANSFORMS))
    if isinstance(transform, ImageTransformPipeline) or is_sample_only_transform(transform):
        raise ConfigError(
            f"transforms.batch ({declared.target}) must be a batch transform, "
            f"got sample transform {type(transform).__name__}.",
        )
    if not callable(transform):
        raise ConfigError(f"transforms.batch ({declared.target}) must be callable, got {type(transform).__name__}.")
    if isinstance(transform, BatchTransformPipeline):
        transform = transform.resolve_targets(prepared.info)

    if getattr(transform, "mixes_targets", False):
        for task_name, task in tasks.items():
            for path, term in iter_loss_terms(task.require_loss(), f"tasks.{task_name}.loss"):
                if getattr(term, "requires_hard_targets", False):
                    raise ConfigError(
                        f"transforms.batch ({declared.target}) mixes targets, which is incompatible with "
                        f"{path} ({type(term).__name__}).",
                    )

    until_epoch = resolve_epoch_threshold(declared.until, config.training.max_epochs, field="transforms.batch.until")
    return transform, until_epoch


def _validate_head_loss_pairs(model: Model, tasks: Mapping[str, Task]) -> None:
    for task_name, task in tasks.items():
        head = model.heads[task_name]
        if getattr(head, "outputs_cosines", False):
            continue
        for path, term in iter_loss_terms(task.require_loss(), f"tasks.{task_name}.loss"):
            if getattr(term, "requires_cosines", False):
                raise ConfigError(
                    f"{path}: {type(term).__name__} requires a head that outputs cosines "
                    f"(e.g. 'head: {{_target_: cosine}}'), got {type(head).__name__}.",
                )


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


def _filter_accepted_kwargs(target: Callable[..., Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    try:
        parameters = inspect.signature(target).parameters
    except (TypeError, ValueError):
        return dict(overrides)
    if any(param.kind is inspect.Parameter.VAR_KEYWORD for param in parameters.values()):
        return dict(overrides)
    accepted = {
        name
        for name, param in parameters.items()
        if param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    return {key: value for key, value in overrides.items() if key in accepted}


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


def _probe_inputs_from_datasets(datasets: Mapping[str, TableDataset]) -> Mapping[str, Any]:
    return collate_batch([select_eval_dataset(datasets)[0]]).inputs


def build_export(config: ExperimentConfig, *, catalog: ComponentCatalog | None = None) -> BuiltExport:
    """Assemble only the model, tasks, data, and exporters needed for standalone checkpoint export.

    Skips training-only components (trackers, losses, metrics, optimizers, callbacks) and bypasses
    backbone warm-start weights because the complete model state is about to be restored strictly.
    """
    catalog = validate_export(config, catalog=catalog)
    exporters = build_exporters(config, catalog)
    prepared, views = _build_data(config, catalog, for_training=False)
    names = config.model.grouped_inputs
    group_size = len(names) if names is not None else views
    tasks = {
        task_name: _build_task_shell(
            task_name, task_config, catalog, prepared, group_size=group_size, named=names is not None
        )
        for task_name, task_config in config.tasks.items()
    }
    task_outputs = {name: task.output_info for name, task in tasks.items()}
    model = _build_model(
        config,
        catalog,
        available_inputs=prepared.info.inputs,
        example_inputs=lambda: _probe_inputs_from_datasets(prepared.datasets),
        task_outputs=task_outputs,
        views=views,
        load_initial_weights=False,
    )
    return BuiltExport(model=model, tasks=tasks, prepared=prepared, exporters=exporters)


def build_experiment(config: ExperimentConfig, *, catalog: ComponentCatalog | None = None) -> BuiltExperiment:
    """Assemble an experiment using the supplied catalog or the process defaults.

    An explicit catalog must already contain all registrations the experiment needs.
    """
    catalog = validate_experiment(config, catalog=catalog)
    return _assemble_experiment(config, catalog)


def _assemble_experiment(config: ExperimentConfig, catalog: ComponentCatalog) -> BuiltExperiment:
    """Build the components after declaration checks and any run-specific seeding."""
    trackers = _build_trackers(config, catalog)
    exporters = build_exporters(config, catalog)
    prepared, views = _build_data(config, catalog)
    tasks, task_outputs, metrics = _build_tasks(config, catalog, prepared, views)
    batch_transform, batch_transform_until_epoch = _build_batch_transform(config, catalog, prepared, tasks, views)
    data = TrainingData(
        prepared.datasets,
        info=prepared.info,
        train_sampler=prepared.train_sampler,
        batch_transform=batch_transform,
        batch_transform_until_epoch=batch_transform_until_epoch,
        **config.data.loader.dataloader_kwargs(),
    )
    model = _build_model(
        config,
        catalog,
        available_inputs=data.dataset_info.inputs,
        example_inputs=data.example_inputs,
        task_outputs=task_outputs,
        views=views,
    )
    _validate_head_loss_pairs(model, tasks)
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
        callbacks=_build_callbacks(config, catalog, model, tasks, has_test=has_test),
        trackers=trackers,
        exporters=exporters,
        prepared=prepared,
    )
