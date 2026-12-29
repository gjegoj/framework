"""Core domain entities shared across framework layers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mlfw.core.errors import ConfigError
from mlfw.core.taxonomy import Geometry, Layout, Modality

if TYPE_CHECKING:
    import torch
    from torch import Tensor


def normalize_input_names(values: str | Sequence[str], *, field: str, allow_empty: bool = False) -> tuple[str, ...]:
    """Keep the caller's input order and reject unordered collections before coercion."""
    if isinstance(values, str):
        names: tuple[str, ...] = (values,)
    elif isinstance(values, Sequence) and not isinstance(values, (bytes, bytearray)):
        names = tuple(values)
    else:
        raise ConfigError(f"{field}: expected string name or ordered sequence, got {type(values).__name__}.")
    if not names and not allow_empty:
        raise ConfigError(f"{field} cannot be empty.")
    for name in names:
        if not isinstance(name, str):
            raise ConfigError(f"{field}: expected string name, got {type(name).__name__}.")
        if not name.strip():
            raise ConfigError(f"{field}: name cannot be empty.")
    if len(set(names)) != len(names):
        raise ConfigError(f"{field}: duplicate names in {list(names)}.")
    return names


def normalize_value_range(value_range: object, *, context: str) -> tuple[float, float]:
    """Validate an inclusive ``(low, high)`` continuous range and return finite floats."""
    if (
        isinstance(value_range, (str, bytes, bytearray))
        or not isinstance(value_range, Sequence)
        or len(value_range) != 2
    ):
        raise ConfigError(
            f"{context}: 'value_range' must be a 2-element [low, high] sequence, got {value_range!r}.",
        )
    raw_low, raw_high = value_range
    if (
        isinstance(raw_low, bool)
        or isinstance(raw_high, bool)
        or not isinstance(raw_low, (int, float))
        or not isinstance(raw_high, (int, float))
    ):
        raise ConfigError(f"{context}: 'value_range' bounds must be finite numbers, got {value_range!r}.")
    low, high = float(raw_low), float(raw_high)
    if not (math.isfinite(low) and math.isfinite(high)):
        raise ConfigError(f"{context}: 'value_range' bounds must be finite numbers, got {value_range!r}.")
    if low >= high:
        raise ConfigError(f"{context}: 'value_range' requires low < high, got [{low}, {high}].")
    return (low, high)


@dataclass(frozen=True, slots=True)
class InputInfo:
    """Metadata describing an input stream in the dataset."""

    name: str
    modality: Modality


@dataclass(frozen=True, slots=True)
class TargetInfo:
    """Task name and the target metadata supplied by its encoder, if any.

    Attributes:
        name (str): Task key shared by model outputs and encoded targets.
        has_target (bool): Whether the batch supplies a target for this task. Schema-only encoders return False
            from ``describe()``; fitted encoders return True from ``fit()``.
        classes (tuple[str, ...] | None): Ordered class vocabulary for categorical or identity targets.
        num_outputs (int | None): Component count of a vector target (``1`` for scalar continuous targets).
        ignore_index (int | None): Sentinel class index excluded from loss and metrics.
        geometry (Geometry): Spatial alignment geometry (``NONE`` or ``MASK``).
        open_set (bool): Whether evaluation splits may contain identities unseen during training.
        value_range (tuple[float, float] | None): Declared inclusive ``(low, high)`` bounds for continuous targets.
    """

    name: str
    classes: tuple[str, ...] | None = None
    num_outputs: int | None = None
    ignore_index: int | None = None
    geometry: Geometry = Geometry.NONE
    open_set: bool = False
    value_range: tuple[float, float] | None = None
    has_target: bool = field(default=True, kw_only=True)

    def __post_init__(self) -> None:
        if not isinstance(self.has_target, bool):
            raise ConfigError(f"TargetInfo '{self.name}': has_target must be a boolean.")
        if not self.has_target and (self.ignore_index is not None or self.open_set):
            raise ConfigError(f"TargetInfo '{self.name}': has_target=False excludes ignore_index and open_set.")
        if self.num_outputs is not None and (type(self.num_outputs) is not int or self.num_outputs < 1):
            raise ConfigError(
                f"TargetInfo '{self.name}': num_outputs must be a positive integer, got {self.num_outputs!r}."
            )
        if self.ignore_index is not None and type(self.ignore_index) is not int:
            raise ConfigError(f"TargetInfo '{self.name}': ignore_index must be an integer, got {self.ignore_index!r}.")
        if self.classes is not None:
            if not self.classes or any(not isinstance(item, str) or not item.strip() for item in self.classes):
                raise ConfigError(f"TargetInfo '{self.name}': classes must be non-empty strings.")
            if len(set(self.classes)) != len(self.classes):
                raise ConfigError(f"TargetInfo '{self.name}': classes contain duplicates.")
        if self.open_set and self.classes is None:
            raise ConfigError(
                f"TargetInfo '{self.name}': open_set=True requires known training classes.",
            )
        if self.value_range is not None:
            if self.classes is not None:
                raise ConfigError(f"TargetInfo '{self.name}': value_range cannot be combined with classes.")
            normalized = normalize_value_range(self.value_range, context=f"TargetInfo '{self.name}'")
            object.__setattr__(self, "value_range", normalized)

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
    """Task predictions and activations captured during the same forward pass.

    For grouped images, ``outputs`` has one tensor of shape ``[B, N, D]`` per task,
    with B dataset rows and N images per row. Activations in ``features`` and
    ``head_features`` retain the flat image axis ``[B * N, ...]`` in row order.
    """

    outputs: dict[str, Tensor]
    features: dict[str, Tensor] = field(default_factory=dict)
    head_features: dict[str, dict[str, Tensor]] = field(default_factory=dict)


def _pin_value(value: Any) -> Any:
    pinner = getattr(value, "pin_memory", None)
    if callable(pinner):
        return pinner()
    if callable(getattr(value, "to", None)):
        return value
    if type(value) is dict:
        return {k: _pin_value(v) for k, v in value.items()}
    if type(value) is list:
        return [_pin_value(v) for v in value]
    if type(value) is tuple:
        return tuple(_pin_value(v) for v in value)
    return value


def _move_value(value: Any, device: torch.device | str) -> Any:
    mover = getattr(value, "to", None)
    if callable(mover):
        return mover(device=device)
    if isinstance(value, dict):
        return {k: _move_value(v, device) for k, v in value.items()}
    if isinstance(value, list):
        return [_move_value(v, device) for v in value]
    if isinstance(value, tuple):
        return tuple(_move_value(v, device) for v in value)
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
    """Collated samples. The size counts dataset rows, including when each row has multiple views."""

    inputs: dict[str, Any]
    size: int
    targets: dict[str, Tensor] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if type(self.size) is not int or self.size < 1:
            raise ConfigError(f"Batch.size must be a positive integer, got {self.size!r}.")

    def __len__(self) -> int:
        return self.size

    def pin_memory(self) -> Batch:
        """Pin host memory for input and target tensors to enable async CUDA transfers."""
        return Batch(
            inputs=_pin_value(self.inputs),
            size=self.size,
            targets=_pin_value(self.targets),
            meta=self.meta,
        )

    def to(self, device: torch.device | str) -> Batch:
        """Move inputs and targets to a device, preserving dtypes and leaving metadata on the host."""
        return Batch(
            inputs=_move_value(self.inputs, device),
            size=self.size,
            targets=_move_value(self.targets, device),
            meta=self.meta,
        )


@dataclass(slots=True, kw_only=True)
class Curve:
    """One line with paired 1-D coordinates and explicit axis titles.

    Return a curve from a metric's ``compute()``, or return a mapping such as
    ``{"baseline": baseline, "candidate": candidate}`` for lines on the same plot.
    """

    x: Tensor
    y: Tensor
    xaxis: str
    yaxis: str


@dataclass(slots=True, kw_only=True)
class Matrix:
    """A two-dimensional metric with optional column (X) and row (Y) labels.

    Return a matrix from a metric's ``compute()``, or return a mapping of names
    to matrices for a separate plot per name.
    """

    values: Tensor
    xaxis: str
    yaxis: str
    xlabels: tuple[str, ...] | None = None
    ylabels: tuple[str, ...] | None = None


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """Metrics returned by evaluating a checkpoint on the test split."""

    metrics: dict[str, float] = field(default_factory=dict)
    by_source: dict[str, dict[str, float]] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RunResult:
    """Summary returned by an experiment run."""

    run_dir: Path
    best_checkpoint: Path | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    by_source: dict[str, dict[str, float]] = field(default_factory=dict)
    exported: dict[str, Path] = field(default_factory=dict)
