"""Validate component declarations against their category and constructor signature."""

from __future__ import annotations

from collections.abc import Collection, Iterator, Mapping
from typing import Any

from pydantic import ValidationError

from mlfw.config.instantiate import resolve_callable, validate_component
from mlfw.config.introspect import unwrap_callable
from mlfw.config.schema import ComponentConfig, ExperimentConfig, TaskConfig, TransformsConfig
from mlfw.core.errors import ConfigError, RegistryError
from mlfw.core.registry import CATALOG, ComponentCatalog, Registry
from mlfw.core.taxonomy import Category, Stage


def split_forwarded_losses(
    component: ComponentConfig,
    registry: Registry[Any],
    *,
    path: str,
) -> tuple[ComponentConfig, dict[str, ComponentConfig]] | None:
    """Separate ``losses`` from a container declaring ``forwards_task_context = True``.

    Returns ``(outer, children)`` where ``outer`` retains all non-``losses`` arguments so unknown
    keys (such as typos in ``weights``) are still checked, or ``None`` when the component does not
    forward task context or cannot be resolved (leaving error formatting to the caller).
    """
    extras = component.extra_kwargs()
    if "losses" not in extras:
        return None
    try:
        factory = resolve_callable(component, registry)
    except ConfigError, RegistryError:
        return None
    if getattr(unwrap_callable(factory), "forwards_task_context", False) is not True:
        return None

    raw_losses = extras.pop("losses")
    if not isinstance(raw_losses, Mapping) or not raw_losses:
        raise ConfigError(
            f"[{path}.losses] Expected a non-empty mapping of loss components, got {type(raw_losses).__name__}."
        )

    children: dict[str, ComponentConfig] = {}
    for name, child_raw in raw_losses.items():
        if not isinstance(name, str) or not name.strip():
            raise ConfigError(f"[{path}.losses] Expected non-empty string loss term names, got {name!r}.")
        child_path = f"{path}.losses.{name}"
        try:
            children[name] = ComponentConfig.model_validate(child_raw, by_alias=True, by_name=False)
        except ValidationError as exc:
            raise ConfigError(f"[{child_path}] {exc}") from exc

    outer = ComponentConfig.model_validate({"_target_": component.target, **extras}, by_alias=True, by_name=False)
    return outer, children


def _validate_loss_component(
    component: ComponentConfig,
    registry: Registry[Any],
    *,
    section: str,
    framework_kwargs: Collection[str],
    deferred_params: Collection[str],
) -> None:
    split = split_forwarded_losses(component, registry, path=section)
    if split is None:
        validate_component(
            component, registry, section=section, framework_kwargs=framework_kwargs, injected=deferred_params
        )
        return
    outer, children = split
    validate_component(
        outer,
        registry,
        section=section,
        framework_kwargs=(*framework_kwargs, "losses"),
        injected=deferred_params,
    )
    for child_name, child_cfg in children.items():
        child_section = f"{section}.losses.{child_name}"
        _reject_supplied_kwargs(child_section, child_cfg, framework_kwargs)
        _validate_loss_component(
            child_cfg,
            registry,
            section=child_section,
            framework_kwargs=framework_kwargs,
            deferred_params=deferred_params,
        )


def _iter_task_components(name: str, task: TaskConfig) -> Iterator[tuple[str, Category, ComponentConfig]]:
    path = f"tasks.{name}"
    yield path, Category.TASKS, task
    if task.target_encoder is not None:
        yield f"{path}.target_encoder", Category.TARGETS, task.target_encoder
    if task.head is not None:
        yield f"{path}.head", Category.HEADS, task.head
    if task.loss is not None:
        yield f"{path}.loss", Category.LOSSES, task.loss
    for metric_name, metric in task.metrics.items():
        yield f"{path}.metrics.{metric_name}", Category.METRICS, metric


def _iter_transforms(transforms: TransformsConfig) -> Iterator[tuple[str, Category, ComponentConfig]]:
    for stage in Stage:
        declared = getattr(transforms, stage)
        if isinstance(declared, ComponentConfig):
            yield f"transforms.{stage}", Category.TRANSFORMS, declared
        elif declared is not None:
            for index, transform in enumerate(declared):
                yield f"transforms.{stage}[{index}]", Category.TRANSFORMS, transform
    if transforms.batch is not None:
        yield "transforms.batch", Category.TRANSFORMS, transforms.batch


def _iter_components(config: ExperimentConfig) -> Iterator[tuple[str, Category, ComponentConfig]]:
    yield "data.source", Category.SOURCES, config.data.source
    if config.data.split is not None:
        yield "data.split", Category.SPLITS, config.data.split
    if config.data.loader.sampler is not None:
        yield "data.loader.sampler", Category.SAMPLERS, config.data.loader.sampler
    for name, encoder in config.data.inputs.items():
        yield f"data.inputs.{name}", Category.INPUTS, encoder
    for name, encoder in config.data.aux.items():
        yield f"data.aux.{name}", Category.INPUTS, encoder

    yield from _iter_transforms(config.transforms)
    yield "model", Category.MODELS, config.model
    if config.model.projection is not None:
        yield "model.projection", Category.PROJECTIONS, config.model.projection
    if config.model.adapter is not None:
        yield "model.adapter", Category.ADAPTERS, config.model.adapter
    for name, task in config.tasks.items():
        yield from _iter_task_components(name, task)

    yield "training.optimizer", Category.OPTIMIZERS, config.training.optimizer
    if config.training.scheduler is not None:
        yield "training.scheduler", Category.SCHEDULERS, config.training.scheduler
    for category, mapping in (
        (Category.CALLBACKS, config.callbacks),
        (Category.TRACKING, config.tracking),
        (Category.EXPORT, config.export),
    ):
        for name, component in mapping.items():
            yield f"{category}.{name}", category, component


def _reject_supplied_kwargs(section: str, component: ComponentConfig, names: Collection[str]) -> None:
    for key in component.extra_kwargs():
        if key in names:
            raise ConfigError(f"{section}.{key} is supplied by the framework. Remove it from the configuration.")


def validate_distillation_components(config: ExperimentConfig, catalog: ComponentCatalog) -> None:
    """Check training-only declarations separately so test and export never resolve a teacher."""
    distillation = config.distillation
    if distillation is None:
        return
    if "distillation" in config.tasks:
        raise ConfigError("tasks.distillation conflicts with distillation logs. Rename the task.")

    model = distillation.teacher.model
    if model is not None:
        if model.projection is not None or model.adapter is not None:
            raise ConfigError("distillation.teacher.model excludes projection and adapter. Use config and checkpoint.")
        validate_component(model, catalog.lookup(Category.MODELS), section="distillation.teacher.model")

    for name, term in distillation.terms.items():
        path = f"distillation.terms.{name}"
        _reject_supplied_kwargs(f"{path}.loss", term.loss, ("mode",))
        validate_component(term.loss, catalog.lookup(Category.LOSSES), section=f"{path}.loss", injected=("mode",))
        if term.projection is not None:
            dimensions = ("in_features", "out_features")
            _reject_supplied_kwargs(f"{path}.projection", term.projection, dimensions)
            validate_component(
                term.projection,
                catalog.lookup(Category.PROJECTIONS),
                section=f"{path}.projection",
                framework_kwargs=dimensions,
            )


def validate_experiment_components(
    config: ExperimentConfig,
    catalog: ComponentCatalog = CATALOG,
    *,
    injected_by_category: Mapping[str, Collection[str]] | None = None,
    categories: Collection[Category] | None = None,
) -> None:
    """Check component signatures using catalog hints and any keywords the caller always passes.

    Use `mlfw.pipeline.validate_experiment` for the same checks as the CLI.
    """
    injected_by_category = injected_by_category or {}
    allowed_categories = set(categories) if categories is not None else None
    for section, category, component in _iter_components(config):
        if allowed_categories is not None and category not in allowed_categories:
            continue
        registry = catalog.lookup(category)
        framework_kwargs = injected_by_category.get(category, ())
        _reject_supplied_kwargs(section, component, framework_kwargs)
        deferred_params = registry.injected_params
        if isinstance(component, TaskConfig):
            deferred_params = deferred_params.union({"weight"})
        if category is Category.LOSSES:
            _validate_loss_component(
                component,
                registry,
                section=section,
                framework_kwargs=framework_kwargs,
                deferred_params=deferred_params,
            )
        else:
            validate_component(
                component, registry, section=section, framework_kwargs=framework_kwargs, injected=deferred_params
            )
