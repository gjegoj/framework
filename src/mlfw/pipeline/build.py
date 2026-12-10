"""Explicit construction of an experiment from validated configuration."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import torch
from lightning.pytorch.callbacks import Callback
from torch import nn
from torch.optim import Optimizer
from torch.optim.optimizer import ParamsT

from mlfw.config import (
    ComponentConfig,
    ExperimentConfig,
    instantiate,
    validate_experiment_components,
)
from mlfw.config.schema import LossTermConfig, MetricConfig
from mlfw.core import (
    CATALOG,
    BatchTransformPipeline,
    Category,
    ComponentCatalog,
    ConfigError,
    DatasetInfo,
    Geometry,
    ImageAligned,
    ImageTransformPipeline,
    InputEncoder,
    Layout,
    SampleTransform,
    Stage,
    TargetEncoder,
    TargetInfo,
    TensorInfo,
)
from mlfw.data import prepare_table_data
from mlfw.losses import CompositeLoss, iter_loss_terms
from mlfw.models import FeatureKey, Head, Model
from mlfw.pipeline.bootstrap import load_builtin_packages
from mlfw.tasks import Task
from mlfw.training import TrainingData, TrainingModule


@dataclass(slots=True)
class BuiltExperiment:
    """Concrete objects assembled for one experiment run."""

    data: TrainingData
    training_module: TrainingModule
    callbacks: list[Callback]


def _reject_unsupported(config: ExperimentConfig) -> None:
    if any(task.lr is not None for task in config.tasks.values()):
        raise ConfigError("per-task learning rates are not supported; configure one training.optimizer.")
    precision = config.training.params().get("precision")
    if not isinstance(precision, bool) and precision in {"16-true", "bf16-true", "64-true", "64", 64}:
        raise ConfigError(
            f"training.precision={precision!r} is not supported; "
            "use mixed precision ('16-mixed' or 'bf16-mixed') or '32-true'.",
        )
    if config.tracking:
        raise ConfigError("Experiment tracking is not supported in this pipeline yet.")
    if config.export:
        raise ConfigError("Model export is not supported in this pipeline yet.")


def _group_masks_by_image_input(
    image_inputs: Sequence[str],
    mask_sources: Mapping[str, InputEncoder | TargetEncoder],
) -> dict[str, tuple[str, ...]]:
    masks_by_image: dict[str, list[str]] = {}

    for mask_name, encoder in mask_sources.items():
        if encoder.geometry is not Geometry.MASK:
            continue
        target_image = encoder.image_input if isinstance(encoder, ImageAligned) else None
        if target_image is None:
            if len(image_inputs) != 1:
                raise ConfigError(
                    f"Mask '{mask_name}' requires explicit 'image_input' when dataset has "
                    f"{len(image_inputs)} image inputs ({list(image_inputs)}).",
                )
            target_image = image_inputs[0]
        elif target_image not in image_inputs:
            raise ConfigError(
                f"Mask '{mask_name}' references unknown or non-image input '{target_image}'; "
                f"available image inputs: {list(image_inputs)}.",
            )
        masks_by_image.setdefault(target_image, []).append(mask_name)

    return {image_key: tuple(mask_keys) for image_key, mask_keys in masks_by_image.items()}


def _build_transforms(
    config: ExperimentConfig,
    catalog: ComponentCatalog,
    inputs: Mapping[str, InputEncoder],
    targets: Mapping[str, TargetEncoder],
    aux: Mapping[str, InputEncoder] | None = None,
) -> dict[str, tuple[SampleTransform, ...]]:
    mask_inputs = [name for name, encoder in inputs.items() if encoder.geometry is Geometry.MASK]
    if mask_inputs:
        raise ConfigError(
            f"Mask inputs {mask_inputs} are not supported in data.inputs; declare auxiliary masks under data.aux.",
        )
    image_inputs = tuple(name for name, encoder in inputs.items() if encoder.geometry is Geometry.IMAGE)
    masks_by_image = _group_masks_by_image_input(image_inputs, targets)
    aux_masks_by_image = _group_masks_by_image_input(image_inputs, aux or {})
    registry = catalog.registry(Category.TRANSFORMS)

    transforms: dict[str, tuple[SampleTransform, ...]] = {}
    for stage in Stage:
        declared = getattr(config.transforms, stage)
        if declared is None:
            continue
        items = (declared,) if isinstance(declared, ComponentConfig) else declared
        resolved: list[SampleTransform] = []
        for item in items:
            transform = instantiate(item, registry)
            if isinstance(transform, BatchTransformPipeline):
                raise ConfigError(
                    f"[transforms.{stage}] Batch transform '{item.target}' cannot be placed in sample transforms.",
                )
            if isinstance(transform, ImageTransformPipeline):
                transform = transform.resolve_targets(image_inputs, masks_by_image, aux_masks_by_image)
            resolved.append(transform)
        transforms[stage] = tuple(resolved)
    return transforms


def _build_data(config: ExperimentConfig, catalog: ComponentCatalog) -> TrainingData:
    source = instantiate(config.data.source, catalog.registry(Category.SOURCES))
    input_registry = catalog.registry(Category.INPUTS)
    inputs = {name: instantiate(encoder, input_registry) for name, encoder in config.data.inputs.items()}
    aux = {name: instantiate(encoder, input_registry) for name, encoder in config.data.aux.items()}
    targets = {
        name: instantiate(task.target_encoder, catalog.registry(Category.TARGETS), name=name)
        for name, task in config.tasks.items()
        if task.target_encoder is not None
    }
    split = instantiate(config.data.split, catalog.registry(Category.SPLITS)) if config.data.split is not None else None
    sampler = (
        instantiate(config.data.loader.sampler, catalog.registry(Category.SAMPLERS))
        if config.data.loader.sampler is not None
        else None
    )
    transforms = _build_transforms(config, catalog, inputs, targets, aux)

    prepared = prepare_table_data(
        source,
        inputs=inputs,
        targets=targets,
        aux=aux,
        split=split,
        transforms=transforms,
        sampler=sampler,
        max_samples=config.data.max_samples,
    )
    return TrainingData(
        prepared.datasets,
        info=prepared.info,
        train_sampler=prepared.train_sampler,
        **config.data.loader.dataloader_kwargs(),
    )


def _instantiate_loss(
    loss_config: ComponentConfig,
    catalog: ComponentCatalog,
    *,
    task_name: str,
    loss_context: Mapping[str, Any],
) -> nn.Module:
    context = dict(loss_context)
    params = loss_config.params()
    for key, expected in list(context.items()):
        if key in params:
            if params[key] != expected:
                raise ConfigError(
                    f"Task '{task_name}' loss {key}={params[key]!r} disagrees with task context ({expected!r}).",
                )
            context.pop(key)
    built = instantiate(loss_config, catalog.registry(Category.LOSSES), context=context)
    if not isinstance(built, nn.Module):
        raise ConfigError(f"Task '{task_name}' loss must build a torch.nn.Module.")
    return built


def _build_task_loss(
    declared: ComponentConfig | dict[str, LossTermConfig],
    catalog: ComponentCatalog,
    *,
    task_name: str,
    loss_context: Mapping[str, Any],
) -> nn.Module:
    if isinstance(declared, ComponentConfig):
        return _instantiate_loss(declared, catalog, task_name=task_name, loss_context=loss_context)
    children = {
        term_name: _instantiate_loss(term_config, catalog, task_name=task_name, loss_context=loss_context)
        for term_name, term_config in declared.items()
    }
    weights = {term_name: term_config.loss_weight for term_name, term_config in declared.items()}
    return CompositeLoss(losses=children, weights=weights)


def _build_task_metrics(
    declared: Mapping[str, MetricConfig],
    *,
    task: Task,
    target_info: TargetInfo,
    catalog: ComponentCatalog,
) -> dict[str | None, dict[str, Any]]:
    metric_registry = catalog.registry(Category.METRICS)
    contexts: dict[str | None, dict[str, Any]] = {}
    built: dict[str | None, dict[str, Any]] = {}
    for metric_name, metric_config in declared.items():
        view = metric_config.view
        if view not in contexts:
            contexts[view] = task.metric_context(target_info, view=view)
        built.setdefault(view, {})[metric_name] = instantiate(metric_config, metric_registry, context=contexts[view])
    return built


def _build_tasks(
    config: ExperimentConfig,
    catalog: ComponentCatalog,
    dataset_info: DatasetInfo,
) -> tuple[dict[str, Task], dict[str, TensorInfo], dict[str, dict[str | None, dict[str, Any]]]]:
    tasks: dict[str, Task] = {}
    predictions: dict[str, TensorInfo] = {}
    metrics: dict[str, dict[str | None, dict[str, Any]]] = {}

    for task_name, task_config in config.tasks.items():
        if task_name not in dataset_info.targets:
            raise ConfigError(f"Task '{task_name}' requires a target_encoder for this pipeline.")
        target_info = dataset_info.targets[task_name]
        task = instantiate(
            task_config,
            catalog.registry(Category.TASKS),
            context={
                "name": task_name,
                "weight": task_config.weight,
                "target_info": target_info,
            },
        )
        if not isinstance(task, Task):
            raise ConfigError(f"Task '{task_name}' must build an mlfw.tasks.Task.")
        if task_config.loss is not None:
            task.set_loss(
                _build_task_loss(
                    task_config.loss,
                    catalog,
                    task_name=task_name,
                    loss_context=task.loss_context(target_info),
                ),
            )
        tasks[task_name] = task
        predictions[task_name] = task.prediction_info(target_info)
        if task_config.metrics:
            metrics[task_name] = _build_task_metrics(
                task_config.metrics,
                task=task,
                target_info=target_info,
                catalog=catalog,
            )

    return tasks, predictions, metrics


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
    data: TrainingData,
    predictions: Mapping[str, TensorInfo],
) -> None:
    known: dict[str, TensorInfo | None] = dict(model.available_features)
    head_plans = []
    sources_to_probe: dict[str, str] = {}
    for task_name, prediction in predictions.items():
        head_config = config.tasks[task_name].head
        default_source = FeatureKey.DECODER if prediction.layout == Layout.SPATIAL else FeatureKey.EMBEDDING
        source = (head_config.source if head_config else None) or default_source
        if source not in known:
            raise ConfigError(f"Task '{task_name}' reads unknown feature '{source}'. Available: {sorted(known)}.")
        provided = head_config.in_features if head_config else None
        if known[source] is None and provided is None:
            sources_to_probe.setdefault(source, task_name)
        head_plans.append((task_name, prediction, head_config, source, provided))

    if sources_to_probe:
        known.update(_probe_feature_info(model, data.example_inputs, sources_to_probe))

    for task_name, prediction, head_config, source, provided in head_plans:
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
            head = model.default_head(source, prediction, in_features)
        else:
            head = instantiate(
                head_config,
                catalog.registry(Category.HEADS),
                in_features=in_features,
                out_features=prediction.channels,
            )
        if not isinstance(head, Head):
            raise ConfigError(f"Task '{task_name}' must build an mlfw.models.Head.")
        try:
            head.validate_layout(feature, prediction)
        except ConfigError as exc:
            raise ConfigError(f"Task '{task_name}', feature '{source}': {exc}") from exc
        model.add_head(
            task_name,
            source,
            head,
            features=head_config.features if head_config else None,
            in_features=provided,
        )


def _build_model(
    config: ExperimentConfig,
    catalog: ComponentCatalog,
    data: TrainingData,
    predictions: Mapping[str, TensorInfo],
) -> Model:
    model = instantiate(config.model, catalog.registry(Category.MODELS))
    if not isinstance(model, Model):
        raise ConfigError(f"model '{config.model.target}' must build an mlfw.models.Model.")
    model.resolve_inputs(data.dataset_info.inputs, config.model.input_name)

    projection = None
    if declared := config.model.projection:
        pooled = model.feature_info.get(FeatureKey.POOLED)
        if pooled is None or pooled.layout != Layout.GLOBAL:
            raise ConfigError("model.projection requires a global 'pooled' feature.")
        out_features = declared.params().get("out_features")
        if type(out_features) is not int or out_features < 1:
            raise ConfigError("model.projection.out_features must be a positive integer.")
        projection = instantiate(declared, catalog.registry(Category.PROJECTIONS), in_features=pooled.channels)
    model.configure_features(config.model.features, projection)
    _attach_heads(model, config, catalog, data, predictions)
    return model


def _build_optimization(
    config: ExperimentConfig,
    catalog: ComponentCatalog,
) -> tuple[Callable[[ParamsT], Optimizer], Callable[[Optimizer], Any] | None]:
    def optimizer_factory(params: ParamsT) -> Optimizer:
        return cast(
            Optimizer,
            instantiate(config.training.optimizer, catalog.registry(Category.OPTIMIZERS), params=params),
        )

    scheduler_config = config.training.scheduler
    if scheduler_config is None:
        return optimizer_factory, None

    def scheduler_factory(optimizer: Optimizer) -> dict[str, Any]:
        policy: dict[str, Any] = {
            "scheduler": instantiate(scheduler_config, catalog.registry(Category.SCHEDULERS), optimizer=optimizer),
            "interval": scheduler_config.interval,
        }
        if scheduler_config.monitor is not None:
            policy["monitor"] = scheduler_config.monitor
        return policy

    return optimizer_factory, scheduler_factory


def _build_callbacks(config: ExperimentConfig, catalog: ComponentCatalog) -> list[Callback]:
    return [instantiate(callback, catalog.registry(Category.CALLBACKS)) for callback in config.callbacks.values()]


def _validate_head_loss_pairs(model: Model, tasks: Mapping[str, Task]) -> None:
    for task_name, task in tasks.items():
        head = model.heads[task_name]
        if getattr(head, "outputs_cosines", False):
            continue
        for path, term in iter_loss_terms(task.loss, f"tasks.{task_name}.loss"):
            if getattr(term, "requires_cosines", False):
                raise ConfigError(
                    f"{path}: {type(term).__name__} requires a head that outputs cosines "
                    f"(e.g. 'head: {{_target_: cosine}}'), got {type(head).__name__}.",
                )


def build_experiment(config: ExperimentConfig, *, catalog: ComponentCatalog = CATALOG) -> BuiltExperiment:
    """Build data, model, tasks, metrics, optimization factories, and callbacks."""
    _reject_unsupported(config)
    load_builtin_packages(catalog)
    validate_experiment_components(config, catalog)

    data = _build_data(config, catalog)
    tasks, predictions, metrics = _build_tasks(config, catalog, data.dataset_info)
    model = _build_model(config, catalog, data, predictions)
    _validate_head_loss_pairs(model, tasks)
    optimizer_factory, scheduler_factory = _build_optimization(config, catalog)

    training_module = TrainingModule(
        model=model,
        tasks=tasks,
        metrics=metrics,
        optimizer_factory=optimizer_factory,
        scheduler_factory=scheduler_factory,
    )
    return BuiltExperiment(data=data, training_module=training_module, callbacks=_build_callbacks(config, catalog))
