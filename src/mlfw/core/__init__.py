"""Core domain entities, errors, ports, and unified registry."""

from mlfw.core.entities import (
    Batch,
    DatasetInfo,
    InputInfo,
    ModelOutput,
    RunResult,
    Sample,
    TargetInfo,
    TensorInfo,
    normalize_value_range,
)
from mlfw.core.errors import ConfigError, DataError, FrameworkError, ModelError, RegistryError
from mlfw.core.ports import (
    BatchTransform,
    BatchTransformPipeline,
    DataSource,
    ExperimentTracker,
    ImageAligned,
    ImageTransformPipeline,
    InputEncoder,
    SampleTransform,
    SplitStrategy,
    TargetEncoder,
)
from mlfw.core.registry import CATALOG, ComponentCatalog, Registry, TypeCoercer
from mlfw.core.taxonomy import Category, Geometry, Layout, Modality, Stage

__all__ = [
    "CATALOG",
    "Batch",
    "BatchTransform",
    "BatchTransformPipeline",
    "Category",
    "ComponentCatalog",
    "ConfigError",
    "DataError",
    "DataSource",
    "DatasetInfo",
    "ExperimentTracker",
    "FrameworkError",
    "Geometry",
    "ImageAligned",
    "ImageTransformPipeline",
    "InputEncoder",
    "InputInfo",
    "Layout",
    "Modality",
    "ModelError",
    "ModelOutput",
    "Registry",
    "RegistryError",
    "RunResult",
    "Sample",
    "SampleTransform",
    "SplitStrategy",
    "Stage",
    "TargetEncoder",
    "TargetInfo",
    "TensorInfo",
    "TypeCoercer",
    "normalize_value_range",
]
