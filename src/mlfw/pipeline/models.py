"""Model assembly, feature probing, projection setup, and head attachment."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from mlfw.config import ComponentConfig, ExperimentConfig, HeadConfig, ModelConfig, instantiate, resolve_callable
from mlfw.core import Category, ComponentCatalog, ConfigError, InputInfo, Layout, Registry, TensorInfo
from mlfw.models import Adapter, FeatureKey, Head, ImageModel, Model
from mlfw.pipeline.data import InputGrouping


def build_model(
    config: ExperimentConfig,
    catalog: ComponentCatalog,
    *,
    available_inputs: Mapping[str, InputInfo],
    example_inputs: Callable[[], Mapping[str, Any]],
    task_outputs: Mapping[str, TensorInfo],
    grouping: InputGrouping,
    load_initial_weights: bool = True,
) -> Model:
    """Instantiate the model, resolve input routing, configure projection/features, and attach heads."""
    model = build_backbone(
        config.model,
        catalog,
        available_inputs=available_inputs,
        grouping=grouping,
        load_initial_weights=load_initial_weights,
    )
    _attach_heads(model, config, catalog, example_inputs, task_outputs)
    return model


def build_backbone(
    config: ModelConfig,
    catalog: ComponentCatalog,
    *,
    available_inputs: Mapping[str, InputInfo],
    grouping: InputGrouping,
    load_initial_weights: bool = True,
) -> Model:
    """Build the feature extractor and route its inputs before attaching any task heads."""
    model_registry = catalog.lookup(Category.MODELS)
    model_config = _resolve_model_config(config, model_registry, load_initial_weights=load_initial_weights)
    model: Model = instantiate(model_config, model_registry)
    if not isinstance(model, Model):
        raise ConfigError(f"model '{config.target}' must build an mlfw.models.Model.")
    if grouping.is_grouped:
        if not isinstance(model, ImageModel):
            raise ConfigError("Grouped inputs require an ImageModel.")
        model.resolve_inputs(available_inputs, config.inputs, views=grouping.views)
    else:
        model.resolve_inputs(available_inputs, config.inputs)

    projection = _build_projection(config.projection, catalog, model)
    model.configure_features(config.features, projection)
    return model


def attach_adapter(
    adapter_config: ComponentConfig | None,
    catalog: ComponentCatalog,
    model: Model,
) -> Adapter | None:
    """Attach an optional in-place parameter-efficient adapter and refresh model feature hooks."""
    if adapter_config is None:
        return None
    adapter = instantiate(adapter_config, catalog.lookup(Category.ADAPTERS), model=model)
    if not isinstance(adapter, Adapter):
        raise ConfigError(f"model.adapter must build an mlfw.models.Adapter, got {type(adapter).__name__}.")
    model.refresh_feature_hooks()
    return adapter


@dataclass(frozen=True, slots=True)
class _HeadPlan:
    task_name: str
    output_info: TensorInfo
    head_config: HeadConfig | None
    source: str
    provided_in_features: int | None


def _resolve_model_config(
    model_config: ModelConfig,
    model_registry: Registry[Any],
    *,
    load_initial_weights: bool,
) -> ComponentConfig:
    if load_initial_weights:
        return model_config
    target = resolve_callable(model_config, model_registry)
    overrides = getattr(target, "initial_weight_overrides", None)
    if not isinstance(overrides, Mapping) or not overrides:
        return model_config
    accepted_overrides = _filter_accepted_kwargs(target, overrides)
    if not accepted_overrides:
        return model_config
    return ComponentConfig.model_validate(
        {"_target_": model_config.target, **model_config.extra_kwargs(), **accepted_overrides}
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


def _build_projection(
    projection_config: ComponentConfig | None,
    catalog: ComponentCatalog,
    model: Model,
) -> nn.Module | None:
    if projection_config is None:
        return None
    pooled = model.feature_info.get(FeatureKey.POOLED)
    if pooled is None or pooled.layout != Layout.GLOBAL:
        raise ConfigError("model.projection requires a global 'pooled' feature.")
    out_features = projection_config.extra_kwargs().get("out_features")
    if type(out_features) is not int or out_features < 1:
        raise ConfigError("model.projection.out_features must be a positive integer.")
    projection: nn.Module = instantiate(
        projection_config, catalog.lookup(Category.PROJECTIONS), in_features=pooled.channels
    )
    return projection


def _attach_heads(
    model: Model,
    config: ExperimentConfig,
    catalog: ComponentCatalog,
    example_inputs: Callable[[], Mapping[str, Any]],
    task_outputs: Mapping[str, TensorInfo],
) -> None:
    known_features: dict[str, TensorInfo | None] = dict(model.available_features)
    plans, sources_to_probe = _plan_heads(known_features, config, task_outputs)

    if sources_to_probe:
        known_features.update(_probe_feature_info(model, example_inputs, sources_to_probe))

    for plan in plans:
        head, in_features = _build_head(model, catalog, plan, known_features[plan.source])
        model.add_head(
            plan.task_name,
            plan.source,
            head,
            features=plan.head_config.features if plan.head_config else None,
            in_features=in_features,
        )


def _plan_heads(
    known_features: Mapping[str, TensorInfo | None],
    config: ExperimentConfig,
    task_outputs: Mapping[str, TensorInfo],
) -> tuple[list[_HeadPlan], dict[str, str]]:
    plans: list[_HeadPlan] = []
    sources_to_probe: dict[str, str] = {}
    for task_name, output_info in task_outputs.items():
        head_config = config.tasks[task_name].head
        default_source = FeatureKey.DECODER if output_info.layout == Layout.SPATIAL else FeatureKey.EMBEDDING
        source = (head_config.source if head_config else None) or default_source
        if source not in known_features:
            available = sorted(map(str, known_features))
            raise ConfigError(f"Task '{task_name}' reads unknown feature '{source}'. Available: {available}.")
        provided_in_features = head_config.in_features if head_config else None
        if known_features[source] is None and provided_in_features is None:
            sources_to_probe.setdefault(source, task_name)
        plans.append(
            _HeadPlan(
                task_name=task_name,
                output_info=output_info,
                head_config=head_config,
                source=source,
                provided_in_features=provided_in_features,
            )
        )
    return plans, sources_to_probe


@contextmanager
def probe_mode(model: Model) -> Generator[None, None, None]:
    """Inspect example outputs without gradients or updates to running statistics."""
    modes = {module: module.training for module in model.modules()}
    try:
        model.eval()
        with torch.no_grad():
            yield
    finally:
        for module, training in modes.items():
            module.training = training


def _probe_feature_info(
    model: Model,
    example_inputs: Callable[[], Mapping[str, Any]],
    sources_to_probe: Mapping[str, str],
) -> dict[str, TensorInfo]:
    with probe_mode(model):
        probed = model.forward_features(example_inputs())

    resolved: dict[str, TensorInfo] = {}
    for source, task_name in sources_to_probe.items():
        try:
            resolved[source] = model.infer_feature_info(source, probed[source])
        except ConfigError as exc:
            raise ConfigError(f"Task '{task_name}': {exc}") from exc
    return resolved


def _build_head(
    model: Model,
    catalog: ComponentCatalog,
    plan: _HeadPlan,
    feature: TensorInfo | None,
) -> tuple[Head, int]:
    if feature is not None and plan.provided_in_features is not None and plan.provided_in_features != feature.channels:
        raise ConfigError(
            f"Task '{plan.task_name}' declares in_features={plan.provided_in_features} for '{plan.source}', "
            f"which has {feature.channels} channels."
        )
    in_features = feature.channels if feature is not None else plan.provided_in_features
    if in_features is None:
        raise ConfigError(f"Task '{plan.task_name}' requires explicit in_features for '{plan.source}'.")
    if plan.head_config is None:
        head = model.default_head(plan.source, plan.output_info, in_features)
    else:
        head = instantiate(
            plan.head_config,
            catalog.lookup(Category.HEADS),
            in_features=in_features,
            out_features=plan.output_info.channels,
        )
    if not isinstance(head, Head):
        raise ConfigError(f"Task '{plan.task_name}' must build an mlfw.models.Head.")
    try:
        head.validate_layout(feature, plan.output_info)
    except ConfigError as exc:
        raise ConfigError(f"Task '{plan.task_name}', feature '{plan.source}': {exc}") from exc
    return head, in_features
