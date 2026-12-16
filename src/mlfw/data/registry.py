"""Data source, split, sampler and encoder registries."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mlfw.core import CATALOG, Category, DataSource, InputEncoder, Registry, SplitStrategy, TargetEncoder

if TYPE_CHECKING:
    from mlfw.data.samplers import TrainSampler

TARGET_PARAMS = ("name",)

source_registry: Registry[DataSource] = CATALOG.registry(Category.SOURCES)
split_registry: Registry[SplitStrategy] = CATALOG.registry(Category.SPLITS)
sampler_registry: Registry[TrainSampler] = CATALOG.registry(Category.SAMPLERS)
input_registry: Registry[InputEncoder] = CATALOG.registry(Category.INPUTS)
target_registry: Registry[TargetEncoder] = CATALOG.registry(Category.TARGETS, injected_params=TARGET_PARAMS)
