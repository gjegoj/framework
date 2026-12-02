"""Explicit construction of an experiment from validated configuration."""

from dataclasses import dataclass
from functools import partial
from typing import Any, cast

from lightning.pytorch.callbacks import Callback
from torch import nn
from torch.optim import Optimizer
from torch.optim.optimizer import ParamsT

from mlfw.config import ComponentConfig, ExperimentConfig, instantiate, instantiate_with_context
from mlfw.core import CATALOG, ComponentCatalog, ConfigError, Stage
from mlfw.data import LoaderOptions, TableDataModule
from mlfw.models import CompositeModel
from mlfw.pipeline.bootstrap import load_builtin_packages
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
    coercers = catalog.type_coercers()
    build = partial(instantiate, coercers=coercers)
    source = build(config.data.source, catalog.registry("sources"))
    inputs = {name: build(encoder, catalog.registry("inputs")) for name, encoder in config.data.inputs.items()}
    targets = {
        name: build(task.target_encoder, catalog.registry("targets"), name=name)
        for name, task in config.tasks.items()
        if task.target_encoder is not None
    }
    split = build(config.data.split, catalog.registry("splits")) if config.data.split is not None else None
    sampler = (
        build(config.data.loader.sampler, catalog.registry("samplers"))
        if config.data.loader.sampler is not None
        else None
    )

    transforms: dict[str, dict[str, AlbumentationsPipeline]] = {}
    for input_name, transform_config in config.transforms.items():
        stage_transforms: dict[str, AlbumentationsPipeline] = {}
        for stage in Stage:
            declarations = getattr(transform_config, stage.value)
            if declarations is None:
                continue
            steps = [build(step, catalog.registry("transforms")) for step in declarations]
            stage_transforms[stage.value] = AlbumentationsPipeline(steps, seed=config.run.seed)
        transforms[input_name] = stage_transforms

    loader = config.data.loader
    return TableDataModule(
        source,
        inputs=inputs,
        targets=targets,
        split=split,
        transforms=transforms,
        loader=LoaderOptions(
            batch_size=loader.batch_size,
            num_workers=loader.num_workers,
            pin_memory=loader.pin_memory,
            persistent_workers=loader.persistent_workers,
        ),
        sampler=sampler,
        max_samples=config.data.max_samples,
    )


def _build_callbacks(config: ExperimentConfig, catalog: ComponentCatalog) -> list[Callback]:
    return [
        instantiate(callback, catalog.registry("callbacks"), coercers=catalog.type_coercers())
        for callback in config.callbacks.values()
    ]


def build_experiment(config: ExperimentConfig, *, catalog: ComponentCatalog = CATALOG) -> BuiltExperiment:
    """Build data, model, objectives, metrics, optimization factories, and callbacks."""
    _reject_unsupported(config)
    load_builtin_packages(catalog)
    coercers = catalog.type_coercers()

    data = _build_data(config, catalog)
    dataset_info = data.prepare()
    backbone = instantiate(config.model.backbone, catalog.registry("backbones"), coercers=coercers)
    num_features = getattr(backbone, "num_features", None)
    if isinstance(num_features, bool) or not isinstance(num_features, int) or num_features <= 0:
        raise ConfigError("Model backbone must expose a positive integer 'num_features'.")

    objectives: dict[str, Any] = {}
    heads: dict[str, nn.Module] = {}
    metrics: dict[Stage, dict[str, dict[str, Any]]] = {stage: {} for stage in Stage}
    input_name = next(iter(config.data.inputs))
    for task_name, task_config in config.tasks.items():
        if task_name not in dataset_info.targets:
            raise ConfigError(f"Task '{task_name}' requires a target_encoder for this pipeline.")
        target_info = dataset_info.targets[task_name]
        loss = (
            instantiate(task_config.loss, catalog.registry("losses"), coercers=coercers)
            if task_config.loss is not None
            else None
        )
        objective = instantiate_with_context(
            task_config,
            catalog.registry("tasks"),
            coercers=coercers,
            name=task_name,
            weight=task_config.weight,
            loss=loss,
        )
        objectives[task_name] = objective
        out_features = objective.out_features(target_info)
        head_config = task_config.head or ComponentConfig(target="linear")
        heads[task_name] = instantiate_with_context(
            head_config,
            catalog.registry("heads"),
            coercers=coercers,
            in_features=num_features,
            out_features=out_features,
        )
        for stage in Stage:
            metrics[stage][task_name] = {
                metric_name: instantiate_with_context(
                    metric_config,
                    catalog.registry("metrics"),
                    coercers=coercers,
                    num_classes=target_info.num_classes,
                )
                for metric_name, metric_config in task_config.metrics.items()
            }

    model = CompositeModel(backbone, heads, input_name=input_name)

    def optimizer_factory(params: ParamsT) -> Optimizer:
        return cast(
            Optimizer,
            instantiate(
                config.training.optimizer,
                catalog.registry("optimizers"),
                coercers=coercers,
                params=params,
            ),
        )

    scheduler_config = config.training.scheduler
    scheduler_factory = None
    if scheduler_config is not None:

        def scheduler_factory(optimizer: Optimizer) -> Any:
            return instantiate(
                scheduler_config,
                catalog.registry("schedulers"),
                coercers=coercers,
                optimizer=optimizer,
            )

    training_module = TrainingModule(
        model=model,
        objectives=objectives,
        metrics=metrics,
        optimizer_factory=optimizer_factory,
        scheduler_factory=scheduler_factory,
        scheduler_interval=scheduler_config.interval if scheduler_config is not None else "epoch",
        scheduler_monitor=scheduler_config.monitor if scheduler_config is not None else None,
    )
    return BuiltExperiment(data=data, training_module=training_module, callbacks=_build_callbacks(config, catalog))
