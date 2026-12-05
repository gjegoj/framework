"""Core domain entities shared across framework layers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mlfw.core.errors import ConfigError, DataError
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

    def __post_init__(self) -> None:
        if self.class_names is not None:
            resolved = len(self.class_names)
            if self.num_classes is None:
                object.__setattr__(self, "num_classes", resolved)
            elif self.num_classes != resolved:
                raise ConfigError(
                    f"TargetInfo '{self.name}': num_classes ({self.num_classes}) does not match "
                    f"len(class_names) ({resolved}).",
                )
        if self.open_set and self.num_classes is None:
            raise ConfigError(
                f"TargetInfo '{self.name}': open_set=True requires known training num_classes or class_names.",
            )


@dataclass(frozen=True, slots=True)
class DatasetInfo:
    """Aggregated dataset metadata produced before building models and tasks."""

    inputs: dict[str, InputInfo]
    targets: dict[str, TargetInfo]
    split_sizes: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class BackboneOutput:
    """Standardized output returned by model backbones."""

    embedding: Tensor | None = None
    feature_maps: tuple[Tensor, ...] | None = None
    modalities: dict[str, Tensor] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ModelOutput:
    """Standardized forward output carrying task predictions alongside backbone features."""

    outputs: dict[str, Tensor]
    features: BackboneOutput


def _infer_batch_size(*mappings: Mapping[str, Any]) -> int | None:
    for mapping in mappings:
        for value in mapping.values():
            shape = getattr(value, "shape", None)
            if shape is not None and len(shape) >= 1:
                return int(shape[0])
            if isinstance(value, (list, tuple)):
                return len(value)
    return None


def _move_value(value: Any, *args: Any, **kwargs: Any) -> Any:
    mover = getattr(value, "to", None)
    if callable(mover):
        return mover(*args, **kwargs)
    if isinstance(value, dict):
        return {k: _move_value(v, *args, **kwargs) for k, v in value.items()}
    if isinstance(value, list):
        return [_move_value(v, *args, **kwargs) for v in value]
    if isinstance(value, tuple):
        return tuple(_move_value(v, *args, **kwargs) for v in value)
    return value


@dataclass(frozen=True, slots=True)
class Sample:
    """One decoded sample flowing between TableDataset, sample transforms, and batch collation."""

    inputs: dict[str, Any]
    targets: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)
    aux: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Batch:
    """Immutable typed batch container flowing between data loaders, transforms, and training."""

    inputs: dict[str, Any]
    targets: dict[str, Tensor] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)
    batch_size: int | None = None

    def __post_init__(self) -> None:
        if self.batch_size is not None and (isinstance(self.batch_size, bool) or self.batch_size < 1):
            raise ConfigError(f"Batch.batch_size must be a positive integer, got {self.batch_size!r}.")
        if self.batch_size is None:
            inferred = _infer_batch_size(self.inputs, self.targets, self.meta)
            if inferred is not None and inferred > 0:
                object.__setattr__(self, "batch_size", inferred)

    def __len__(self) -> int:
        if self.batch_size is None:
            raise DataError("Batch has no known batch_size.")
        return self.batch_size

    def to(self, *args: Any, **kwargs: Any) -> Batch:
        """Return a new Batch with all tensor-like values in `inputs` and `targets` moved."""
        return Batch(
            inputs={k: _move_value(v, *args, **kwargs) for k, v in self.inputs.items()},
            targets={k: _move_value(v, *args, **kwargs) for k, v in self.targets.items()},
            meta=self.meta,
            batch_size=self.batch_size,
        )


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
