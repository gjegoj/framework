"""Explicit construction of an experiment from validated configuration."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, cast

from lightning.pytorch.callbacks import Callback
from torch import nn
from torch.optim import Optimizer
from torch.optim.optimizer import ParamsT

from mlfw.config import ComponentConfig, ExperimentConfig, instantiate, instantiate_with_context
from mlfw.core import CATALOG, Category, ComponentCatalog, ConfigError, DatasetInfo, Geometry, SampleTransform, Stage
from mlfw.data import TableDataModule
from mlfw.models import CompositeModel
from mlfw.pipeline.bootstrap import load_builtin_packages
from mlfw.tasks import Objective
from mlfw.training import TrainingModule
from mlfw.transforms import AlbumentationsPipeline


@dataclass(slots=True)
class BuiltExperiment:
    """Concrete objects assembled for one experiment run."""

    data: TableDataModule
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


def _build_data(config: ExperimentConfig, catalog: ComponentCatalog) -> TableDataModule:
    source = instantiate(config.data.source, catalog.registry(Category.SOURCES))
    inputs = {
        name: instantiate(encoder, catalog.registry(Category.INPUTS)) for name, encoder in config.data.inputs.items()
    }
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

    transforms: dict[str, dict[str, SampleTransform | Sequence[SampleTransform]]] = {}
    for input_name, transform_config in config.transforms.items():
        stage_transforms: dict[str, SampleTransform | Sequence[SampleTransform]] = {}
        is_image = inputs[input_name].geometry is Geometry.IMAGE
        for stage in Stage:
            declarations = getattr(transform_config, stage.value)
            if declarations is None:
                continue
            steps = [instantiate(step, catalog.registry(Category.TRANSFORMS)) for step in declarations]
            stage_transforms[stage.value] = AlbumentationsPipeline(steps) if is_image else steps
        transforms[input_name] = stage_transforms

    loader = config.data.loader
    return TableDataModule(
        source,
        inputs=inputs,
        targets=targets,
        split=split,
        transforms=transforms,
        batch_size=loader.batch_size,
        loader_kwargs=loader.dataloader_kwargs(),
        sampler=sampler,
        max_samples=config.data.max_samples,
    )


def _build_backbone(config: ExperimentConfig, catalog: ComponentCatalog) -> tuple[nn.Module, int]:
    backbone = instantiate(config.model.backbone, catalog.registry(Category.BACKBONES))
    num_features = getattr(backbone, "num_features", None)
    if isinstance(num_features, bool) or not isinstance(num_features, int) or num_features <= 0:
        raise ConfigError("Model backbone must expose a positive integer 'num_features'.")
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

    data = _build_data(config, catalog)
    dataset_info = data.prepare()
    backbone, num_features = _build_backbone(config, catalog)
    objectives, heads, metrics = _build_tasks_and_heads(config, catalog, dataset_info, num_features)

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
