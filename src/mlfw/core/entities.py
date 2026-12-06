"""Core domain entities shared across framework layers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mlfw.core.errors import ConfigError, DataError
from mlfw.core.taxonomy import Geometry, Layout, Modality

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
    classes: tuple[str, ...] | None = None
    num_outputs: int | None = None
    ignore_index: int | None = None
    geometry: Geometry = Geometry.NONE
    open_set: bool = False

    def __post_init__(self) -> None:
        if self.classes is not None:
            if not self.classes or any(not isinstance(item, str) or not item.strip() for item in self.classes):
                raise ConfigError(f"TargetInfo '{self.name}': classes must be non-empty strings.")
            if len(set(self.classes)) != len(self.classes):
                raise ConfigError(f"TargetInfo '{self.name}': classes contain duplicates.")
        if self.open_set and self.classes is None:
            raise ConfigError(
                f"TargetInfo '{self.name}': open_set=True requires known training classes.",
            )

    @property
    def num_classes(self) -> int | None:
        """Number of declared classes, or learned training identities when ``open_set`` is True."""
        return None if self.classes is None else len(self.classes)


@dataclass(frozen=True, slots=True)
class DatasetInfo:
    """Aggregated dataset metadata produced before building models and tasks."""

    inputs: dict[str, InputInfo]
    targets: dict[str, TargetInfo]
    split_sizes: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class TensorInfo:
    """Common shape contract at the model and objective extension boundaries."""

    layout: Layout
    channels: int

    def __post_init__(self) -> None:
        if not isinstance(self.layout, Layout):
            allowed = ", ".join(repr(item.value) for item in Layout)
            raise ConfigError(f"{type(self).__name__}.layout must be a Layout ({allowed}), got {self.layout!r}.")
        if type(self.channels) is not int or self.channels < 1:
            raise ConfigError(f"{type(self).__name__}.channels must be a positive integer, got {self.channels!r}.")


@dataclass(frozen=True, slots=True)
class ModelOutput:
    """Task predictions and activations captured during the same forward pass."""

    outputs: dict[str, Tensor]
    features: dict[str, Tensor] = field(default_factory=dict)
    head_features: dict[str, dict[str, Tensor]] = field(default_factory=dict)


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
    size: int | None = None

    def __post_init__(self) -> None:
        if self.size is not None and (isinstance(self.size, bool) or self.size < 1):
            raise ConfigError(f"Batch.size must be a positive integer, got {self.size!r}.")
        if self.size is None:
            inferred = _infer_batch_size(self.inputs, self.targets, self.meta)
            if inferred is not None and inferred > 0:
                object.__setattr__(self, "size", inferred)

    def __len__(self) -> int:
        if self.size is None:
            raise DataError("Batch has no known size.")
        return self.size

    def to(self, *args: Any, **kwargs: Any) -> Batch:
        """Return a new Batch with all tensor-like values in `inputs` and `targets` moved."""
        return Batch(
            inputs={k: _move_value(v, *args, **kwargs) for k, v in self.inputs.items()},
            targets={k: _move_value(v, *args, **kwargs) for k, v in self.targets.items()},
            meta=self.meta,
            size=self.size,
        )


@dataclass(frozen=True, slots=True)
class RunResult:
    """Summary returned by an experiment run."""

    run_dir: Path
    best_checkpoint: Path | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    exported: dict[str, Path] = field(default_factory=dict)
