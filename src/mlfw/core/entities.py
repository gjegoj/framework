"""Core domain entities shared across framework layers."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mlfw.core.taxonomy import Geometry, Modality

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(frozen=True, slots=True)
class InputInfo:
    """Metadata describing an input stream in the dataset."""

    name: str
    modality: Modality


@dataclass(frozen=True, slots=True)
class TargetInfo:
    """Objective dataset facts about a target discovered from the training split."""

    name: str
    num_classes: int | None = None
    class_names: tuple[str, ...] | None = None
    num_outputs: int | None = None
    ignore_index: int | None = None
    geometry: Geometry = Geometry.NONE
    open_set: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.class_names is not None:
            resolved = len(self.class_names)
            if self.num_classes is None:
                object.__setattr__(self, "num_classes", resolved)
            elif self.num_classes != resolved:
                raise ValueError(
                    f"TargetInfo '{self.name}': num_classes ({self.num_classes}) does not match "
                    f"len(class_names) ({resolved}).",
                )
        if self.open_set and self.num_classes is None:
            raise ValueError(
                f"TargetInfo '{self.name}': open_set=True requires known training num_classes or class_names.",
            )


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
