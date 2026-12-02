"""Core domain entities, errors, ports, and unified registry."""

from mlfw.core.entities import (
    BackboneOutput,
    Batch,
    DatasetInfo,
    InputInfo,
    PreprocessInfo,
    RunResult,
    TargetInfo,
    TaskContext,
)
from mlfw.core.errors import ConfigError, DataError, FrameworkError, RegistryError
from mlfw.core.ports import (
    DataSource,
    ExperimentTracker,
    InputEncoder,
    Model,
    Objective,
    ObjectiveResult,
    SampleTransform,
    SplitStrategy,
)
from mlfw.core.registry import CATALOG, ComponentCatalog, Registry, TypeCoercer
from mlfw.core.taxonomy import Geometry, Modality, Stage

__all__ = [
    "CATALOG",
    "BackboneOutput",
    "Batch",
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
    "Objective",
    "ObjectiveResult",
    "PreprocessInfo",
    "Registry",
    "RegistryError",
    "RunResult",
    "SampleTransform",
    "SplitStrategy",
    "Stage",
    "TargetInfo",
    "TaskContext",
    "TypeCoercer",
]
