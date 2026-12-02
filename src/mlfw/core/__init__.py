"""Core domain entities, errors, ports, and unified registry."""

from mlfw.core.entities import (
    BackboneOutput,
    Batch,
    DatasetInfo,
    InputInfo,
    Modality,
    PreprocessInfo,
    RunResult,
    TargetInfo,
    TargetKind,
    TaskContext,
)
from mlfw.core.errors import ConfigError, FrameworkError, RegistryError
from mlfw.core.ports import (
    ExperimentTracker,
    Model,
    Objective,
    ObjectiveResult,
    SampleTransform,
    SplitStrategy,
)
from mlfw.core.registry import CATALOG, ComponentCatalog, Registry, TypeCoercer

__all__ = [
    "CATALOG",
    "BackboneOutput",
    "Batch",
    "ComponentCatalog",
    "ConfigError",
    "DatasetInfo",
    "ExperimentTracker",
    "FrameworkError",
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
    "TargetInfo",
    "TargetKind",
    "TaskContext",
    "TypeCoercer",
]
