"""Core domain entities, errors, ports, and unified registry."""

from mlfw.core.entities import (
    BackboneOutput,
    Batch,
    DatasetInfo,
    InputInfo,
    ModelOutput,
    RunResult,
    Sample,
    TargetInfo,
    TaskContext,
)
from mlfw.core.errors import ConfigError, DataError, FrameworkError, RegistryError
from mlfw.core.ports import (
    DataSource,
    ExperimentTracker,
    InputEncoder,
    Model,
    SampleTransform,
    SpatialMaskTarget,
    SplitAwareTarget,
    SplitStrategy,
    TargetEncoder,
)
from mlfw.core.registry import CATALOG, ComponentCatalog, Registry, TypeCoercer
from mlfw.core.taxonomy import Category, Geometry, Modality, Stage

__all__ = [
    "CATALOG",
    "BackboneOutput",
    "Batch",
    "Category",
    "ComponentCatalog",
    "ConfigError",
    "DataError",
    "DataSource",
    "DatasetInfo",
    "ExperimentTracker",
    "FrameworkError",
    "Geometry",
    "InputEncoder",
    "InputInfo",
    "Modality",
    "Model",
    "ModelOutput",
    "Registry",
    "RegistryError",
    "RunResult",
    "Sample",
    "SampleTransform",
    "SpatialMaskTarget",
    "SplitAwareTarget",
    "SplitStrategy",
    "Stage",
    "TargetEncoder",
    "TargetInfo",
    "TaskContext",
    "TypeCoercer",
]
