"""Core domain entities shared across framework layers."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from torch import Tensor


class Modality(StrEnum):
    """Supported dataset input modalities."""

    IMAGE = "image"
    TEXT = "text"


class TargetKind(StrEnum):
    """Domain target types discovered from the dataset."""

    MULTICLASS = "multiclass"
    BINARY = "binary"
    MULTILABEL = "multilabel"
    HIERARCHICAL = "hierarchical"
    MASK = "mask"
    BINARY_MASK = "binary_mask"
    CONTINUOUS = "continuous"
    PAIR_ID = "pair_id"


@dataclass(frozen=True, slots=True)
class InputInfo:
    """Metadata describing an input stream in the dataset."""

    name: str
    modality: Modality


@dataclass(frozen=True, slots=True)
class TargetInfo:
    """Metadata describing a prediction target discovered from the dataset."""

    name: str
    kind: TargetKind
    num_classes: int | None = None
    class_names: tuple[str, ...] | None = None
    num_outputs: int | None = None
    ignore_index: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class PreprocessInfo:
    """Image preprocessing parameters extracted from the explicit transform pipeline."""

    image_size: tuple[int, int] | None = None
    mean: tuple[float, ...] | None = None
    std: tuple[float, ...] | None = None
    channels: int | None = None


@dataclass(frozen=True, slots=True)
class DatasetInfo:
    """Aggregated dataset metadata produced before building models and tasks."""

    inputs: dict[str, InputInfo]
    targets: dict[str, TargetInfo]
    preprocess: dict[str, PreprocessInfo] = field(default_factory=dict)
    split_sizes: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class BackboneOutput:
    """Standardized output returned by model backbones."""

    embedding: Tensor | None = None
    feature_maps: tuple[Tensor, ...] | None = None
    modalities: dict[str, Tensor] = field(default_factory=dict)


@dataclass(slots=True)
class Batch:
    """Typed batch container flowing between data loaders, transforms, and training."""

    inputs: dict[str, Any]
    targets: dict[str, Tensor] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class TaskContext:
    """Explicit build context passed to tasks and heads."""

    task_name: str
    target_info: TargetInfo
    in_features: int
    feature_channels: tuple[int, ...] | None = None


@dataclass(frozen=True, slots=True)
class RunResult:
    """Summary returned by an experiment run."""

    run_dir: Path
    best_checkpoint: Path | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    exported: dict[str, Path] = field(default_factory=dict)
