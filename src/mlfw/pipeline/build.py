"""Explicit construction of an experiment from validated configuration."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, cast

from lightning.pytorch.callbacks import Callback
from torch import nn
from torch.optim import Optimizer
from torch.optim.optimizer import ParamsT

from mlfw.config import (
    ComponentConfig,
    ExperimentConfig,
    instantiate,
    instantiate_with_context,
    validate_experiment_components,
)
from mlfw.core import (
    CATALOG,
    Category,
    ComponentCatalog,
    ConfigError,
    DatasetInfo,
    Geometry,
    ImageTransformPipeline,
    InputEncoder,
    ModelError,
    SampleTransform,
    SpatialMaskTarget,
    Stage,
    TargetEncoder,
)
from mlfw.data import prepare_table_data
from mlfw.models import CompositeModel
from mlfw.pipeline.bootstrap import load_builtin_packages
from mlfw.tasks import Objective
from mlfw.training import TrainingData, TrainingModule


@dataclass(slots=True)
class BuiltExperiment:
    """Concrete objects assembled for one experiment run."""

    data: TrainingData
    training_module: TrainingModule
    callbacks: list[Callback]


def _reject_unsupported(config: ExperimentConfig) -> None:
    if len(config.data.inputs) != 1:
        raise ConfigError("The classification pipeline requires exactly one input.")
    if any(task.lr is not None for task in config.tasks.values()):
        raise ConfigError("per-task learning rates are not supported; configure one training.optimizer.")
    if config.tracking:
        raise ConfigError("Experiment tracking is not supported in this pipeline yet.")
    if config.export:
        raise ConfigError("Model export is not supported in this pipeline yet.")


def _group_masks_by_image_input(
    inputs: Mapping[str, InputEncoder],
    mask_sources: Mapping[str, InputEncoder | TargetEncoder],
) -> dict[str, tuple[str, ...]]:
    image_inputs = [name for name, encoder in inputs.items() if encoder.geometry is Geometry.IMAGE]
    masks_by_image: dict[str, list[str]] = {}

    for mask_name, encoder in mask_sources.items():
        if encoder.geometry is not Geometry.MASK:
            continue
        target_image = encoder.image_input if isinstance(encoder, SpatialMaskTarget) else None
        if target_image is None:
            if len(image_inputs) != 1:
                raise ConfigError(
                    f"Mask '{mask_name}' requires explicit 'image_input' when dataset has "
                    f"{len(image_inputs)} image inputs ({image_inputs}).",
                )
            target_image = image_inputs[0]
        elif target_image not in image_inputs:
            raise ConfigError(
                f"Mask '{mask_name}' references unknown or non-image input '{target_image}'; "
                f"available image inputs: {image_inputs}.",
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
    masks_by_image = _group_masks_by_image_input(inputs, targets)
    aux_masks_by_image = _group_masks_by_image_input(inputs, aux or {})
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


def _build_backbone(config: ExperimentConfig, catalog: ComponentCatalog) -> tuple[nn.Module, int]:
    backbone = instantiate(config.model.backbone, catalog.registry(Category.BACKBONES))
    num_features = getattr(backbone, "num_features", None)
    if isinstance(num_features, bool) or not isinstance(num_features, int) or num_features <= 0:
        raise ModelError("Model backbone must expose a positive integer 'num_features'.")
    return backbone, num_features


def _build_tasks_and_heads(
    config: ExperimentConfig,
    catalog: ComponentCatalog,
    dataset_info: DatasetInfo,
    num_features: int,
) -> tuple[dict[str, Objective], dict[str, nn.Module], dict[str, dict[str, Any]]]:
    objectives: dict[str, Objective] = {}
    heads: dict[str, nn.Module] = {}
    metrics: dict[str, dict[str, Any]] = {}

    for task_name, task_config in config.tasks.items():
        if task_name not in dataset_info.targets:
            raise ConfigError(f"Task '{task_name}' requires a target_encoder for this pipeline.")
        target_info = dataset_info.targets[task_name]
        loss = (
            instantiate(task_config.loss, catalog.registry(Category.LOSSES)) if task_config.loss is not None else None
        )
        objective = cast(
            Objective,
            instantiate_with_context(
                task_config,
                catalog.registry(Category.TASKS),
                name=task_name,
                weight=task_config.weight,
                loss=loss,
            ),
        )
        objectives[task_name] = objective
        out_features = objective.out_features(target_info)
        head_config = task_config.head or ComponentConfig(target=objective.default_head_target())
        heads[task_name] = instantiate_with_context(
            head_config,
            catalog.registry(Category.HEADS),
            in_features=num_features,
            out_features=out_features,
        )
        metric_ctx = objective.metric_context(target_info)
        if task_config.metrics:
            metrics[task_name] = {
                metric_name: instantiate_with_context(
                    metric_config,
                    catalog.registry(Category.METRICS),
                    **metric_ctx,
                )
                for metric_name, metric_config in task_config.metrics.items()
            }

    return objectives, heads, metrics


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


def build_experiment(config: ExperimentConfig, *, catalog: ComponentCatalog = CATALOG) -> BuiltExperiment:
    """Build data, model, objectives, metrics, optimization factories, and callbacks."""
    _reject_unsupported(config)
    load_builtin_packages(catalog)
    validate_experiment_components(config, catalog)

    data = _build_data(config, catalog)
    backbone, num_features = _build_backbone(config, catalog)
    objectives, heads, metrics = _build_tasks_and_heads(config, catalog, data.dataset_info, num_features)

    input_name = next(iter(config.data.inputs))
    model = CompositeModel(backbone, heads, input_name=input_name)
    optimizer_factory, scheduler_factory = _build_optimization(config, catalog)

    training_module = TrainingModule(
        model=model,
        objectives=objectives,
        metrics=metrics,
        optimizer_factory=optimizer_factory,
        scheduler_factory=scheduler_factory,
    )
    return BuiltExperiment(data=data, training_module=training_module, callbacks=_build_callbacks(config, catalog))
