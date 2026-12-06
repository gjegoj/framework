"""Assemble model features, shared projection, and independent task heads."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import cache
from typing import Any

import torch
from torch import Tensor

from mlfw.config import ExperimentConfig, instantiate
from mlfw.config.schema import ModelConfig
from mlfw.core import Category, ComponentCatalog, ConfigError, Layout, TensorInfo
from mlfw.models import FeatureKey, Head, Model
from mlfw.training import TrainingData


def _probe(model: Model, example_inputs: Callable[[], Mapping[str, Any]]) -> dict[str, Tensor]:
    modes = {module: module.training for module in model.modules()}
    try:
        model.eval()
        with torch.no_grad():
            return model.forward_features(example_inputs())
    finally:
        for module, training in modes.items():
            module.training = training


def _instantiate_model(config: ModelConfig, catalog: ComponentCatalog, data: TrainingData) -> Model:
    model = instantiate(config, catalog.registry(Category.MODELS))
    if not isinstance(model, Model):
        raise ConfigError(f"model '{config.target}' must build an mlfw.models.Model.")
    model.resolve_inputs(data.dataset_info.inputs, config.input_name)
    return model


def _configure_features(model: Model, config: ModelConfig, catalog: ComponentCatalog) -> None:
    projection = None
    if declared := config.projection:
        pooled = model.feature_info.get(FeatureKey.POOLED)
        if pooled is None or pooled.layout != Layout.GLOBAL:
            raise ConfigError("model.projection requires a global 'pooled' feature.")
        out_features = declared.params().get("out_features")
        if type(out_features) is not int or out_features < 1:
            raise ConfigError("model.projection.out_features must be a positive integer.")
        projection = instantiate(declared, catalog.registry(Category.PROJECTIONS), in_features=pooled.channels)

    model.configure_features(config.features, projection)


def _probe_feature(
    task_name: str,
    source: str,
    known: dict[str, TensorInfo | None],
    probe: Callable[[], dict[str, Tensor]],
) -> TensorInfo:
    value = probe()[source]
    if value.ndim not in (2, 4):
        raise ConfigError(
            f"Task '{task_name}' reads '{source}' with shape {tuple(value.shape)}; "
            "declare in_features for a custom head."
        )
    info = TensorInfo(Layout.GLOBAL if value.ndim == 2 else Layout.SPATIAL, value.shape[1])
    known[source] = info
    return info


def _resolve_head_input(
    task_name: str,
    source: str,
    provided: int | None,
    known: Mapping[str, TensorInfo | None],
) -> tuple[int, TensorInfo | None]:
    info = known[source]
    if info is None:
        assert provided is not None
        return provided, None
    if provided is not None and provided != info.channels:
        raise ConfigError(
            f"Task '{task_name}' declares in_features={provided} for '{source}', which has {info.channels} channels."
        )
    return info.channels, info


def build_model(
    config: ExperimentConfig,
    catalog: ComponentCatalog,
    data: TrainingData,
    predictions: Mapping[str, TensorInfo],
) -> Model:
    model = _instantiate_model(config.model, catalog, data)
    _configure_features(model, config.model, catalog)
    known: dict[str, TensorInfo | None] = dict(model.available_features)
    probe = cache(lambda: _probe(model, data.example_inputs))

    planned = []
    for task_name, prediction in predictions.items():
        head_config = config.tasks[task_name].head
        default_source = FeatureKey.DECODER if prediction.layout == Layout.SPATIAL else FeatureKey.EMBEDDING
        source = (head_config.source if head_config else None) or default_source
        if source not in known:
            raise ConfigError(f"Task '{task_name}' reads unknown feature '{source}'. Available: {sorted(known)}.")
        provided = head_config.in_features if head_config else None
        planned.append((task_name, prediction, head_config, source, provided))

    # Populate all probed feature metadata first so layout validation is independent of task order.
    for task_name, _, _, source, provided in planned:
        if known[source] is None and provided is None:
            _probe_feature(task_name, source, known, probe)

    for task_name, prediction, head_config, source, provided in planned:
        in_features, feature = _resolve_head_input(task_name, source, provided, known)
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
    return model
