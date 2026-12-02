"""Core domain entities, errors, ports, and unified registry."""

from src.core.entities import (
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
from src.core.errors import ConfigError, FrameworkError, RegistryError
from src.core.ports import (
    BatchTransform,
    ExperimentTracker,
    Model,
    Objective,
    ObjectiveResult,
    SampleTransform,
    SampleVisualizer,
    SplitStrategy,
)
from src.core.registry import CATALOG, ComponentCatalog, Registry, RegistryEntry

__all__ = [
    "CATALOG",
    "BackboneOutput",
    "Batch",
    "BatchTransform",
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
    "RegistryEntry",
    "RegistryError",
    "RunResult",
    "SampleTransform",
    "SampleVisualizer",
    "SplitStrategy",
    "TargetInfo",
    "TargetKind",
    "TaskContext",
]
