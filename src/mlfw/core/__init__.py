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
from mlfw.core.errors import ConfigError, DataError, FrameworkError, ModelError, RegistryError
from mlfw.core.ports import (
    DataSource,
    ExperimentTracker,
    ImageTransformPipeline,
    InputEncoder,
    Model,
    SampleTransform,
    SpatialMaskTarget,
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
    "ImageTransformPipeline",
    "InputEncoder",
    "InputInfo",
    "Modality",
    "Model",
    "ModelError",
    "ModelOutput",
    "Registry",
    "RegistryError",
    "RunResult",
    "Sample",
    "SampleTransform",
    "SpatialMaskTarget",
    "SplitStrategy",
    "Stage",
    "TargetEncoder",
    "TargetInfo",
    "TaskContext",
    "TypeCoercer",
]
