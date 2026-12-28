"""Extensible label entities for sample fields."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np


def _require_non_empty_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string; got {value!r}.")
    return value


def _require_finite_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite real number; got {type(value).__name__}.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite; got {value!r}.")
    return result


class Label:
    """Base type for all visual annotations attached to a sample field.

    Subclasses declare a unique ``kind`` class variable so renderers and serializers can dispatch
    without coupling this module to any specific ML framework or UI layer.
    """

    __slots__ = ()
    kind: ClassVar[str]


@dataclass(frozen=True, slots=True)
class Classification(Label):
    """Single class label with an optional prediction confidence.

    Args:
        label (str): Non-empty class name.
        confidence (float | None): Optional finite confidence score.
    """

    kind: ClassVar[str] = "classification"

    label: str
    confidence: float | None = None

    def __post_init__(self) -> None:
        _require_non_empty_str(self.label, "Classification.label")
        if self.confidence is not None:
            object.__setattr__(self, "confidence", _require_finite_float(self.confidence, "Classification.confidence"))


@dataclass(frozen=True, slots=True)
class Classifications(Label):
    """Collection of class labels for multi-label or top-k annotations.

    Args:
        classifications (tuple[Classification, ...]): Ordered tuple of class labels.
    """

    kind: ClassVar[str] = "classifications"

    classifications: tuple[Classification, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.classifications, tuple):
            raise TypeError(
                f"Classifications.classifications must be a tuple; got {type(self.classifications).__name__}."
            )
        for index, item in enumerate(self.classifications):
            if not isinstance(item, Classification):
                raise TypeError(
                    f"Classifications.classifications[{index}] must be a Classification; got {type(item).__name__}."
                )

    def __len__(self) -> int:
        return len(self.classifications)

    def __iter__(self) -> Iterator[Classification]:
        return iter(self.classifications)


@dataclass(frozen=True, slots=True, eq=False)
class Segmentation(Label):
    """Per-class boolean masks aligned to the sample image.

    Storing one boolean mask per class supports overlapping multi-label masks as well as mutually
    exclusive semantic maps and allows toggling individual classes in the viewer.

    Args:
        masks (dict[str, np.ndarray]): Mapping from class name to 2D boolean ``[H, W]`` mask.
            All masks must share the same non-empty ``(H, W)`` shape.
    """

    kind: ClassVar[str] = "segmentation"

    masks: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.masks, Mapping):
            raise TypeError(f"Segmentation.masks must be a mapping; got {type(self.masks).__name__}.")
        copied: dict[str, np.ndarray] = {}
        expected_shape: tuple[int, int] | None = None
        for name, mask in self.masks.items():
            _require_non_empty_str(name, "Segmentation mask class name")
            if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_ or mask.ndim != 2:
                shape_info = getattr(mask, "shape", None)
                dtype_info = getattr(mask, "dtype", type(mask).__name__)
                raise ValueError(
                    f"Segmentation mask {name!r} must be a 2D bool ndarray; got dtype={dtype_info}, shape={shape_info}."
                )
            height, width = int(mask.shape[0]), int(mask.shape[1])
            if height <= 0 or width <= 0:
                raise ValueError(f"Segmentation mask {name!r} must have non-zero dimensions; got {(height, width)}.")
            if expected_shape is None:
                expected_shape = (height, width)
            elif (height, width) != expected_shape:
                raise ValueError(f"Segmentation mask {name!r} has shape {(height, width)}, expected {expected_shape}.")
            copied[name] = mask
        object.__setattr__(self, "masks", copied)

    @property
    def shape(self) -> tuple[int, int] | None:
        """Spatial ``(height, width)`` shape shared by all masks, or ``None`` when empty."""
        first = next(iter(self.masks.values()), None)
        if first is None:
            return None
        return int(first.shape[0]), int(first.shape[1])

    @classmethod
    def from_index_mask(
        cls,
        mask: np.ndarray,
        classes: Sequence[str] | Mapping[int, str],
        *,
        ignore_index: int | None = None,
        include_empty: bool = False,
    ) -> Segmentation:
        """Build a ``Segmentation`` from a 2D integer index map.

        Args:
            mask (np.ndarray): 2D integer array of shape ``[H, W]`` holding class indices.
            classes (Sequence[str] | Mapping[int, str]): Class names ordered by index, or an
                explicit ``index -> name`` mapping.
            ignore_index (int | None): Optional index value to skip when building masks.
            include_empty (bool): When ``True``, include all-false masks for absent classes.

        Returns:
            Segmentation: Boolean per-class masks extracted from ``mask``.
        """
        if not isinstance(mask, np.ndarray) or not np.issubdtype(mask.dtype, np.integer) or mask.ndim != 2:
            shape_info = getattr(mask, "shape", None)
            dtype_info = getattr(mask, "dtype", type(mask).__name__)
            raise ValueError(f"Index mask must be a 2D integer ndarray; got dtype={dtype_info}, shape={shape_info}.")
        if mask.shape[0] <= 0 or mask.shape[1] <= 0:
            raise ValueError(f"Index mask must have non-zero dimensions; got {mask.shape}.")

        index_to_name = _resolve_index_map(classes)
        result: dict[str, np.ndarray] = {}
        for idx, name in index_to_name.items():
            if ignore_index is not None and idx == ignore_index:
                continue
            binary = np.asarray(mask == idx, dtype=np.bool_)
            if include_empty or bool(binary.any()):
                result[name] = binary
        return cls(masks=result)


def _resolve_index_map(classes: Sequence[str] | Mapping[int, str]) -> dict[int, str]:
    if isinstance(classes, Mapping):
        resolved: dict[int, str] = {}
        seen_names: set[str] = set()
        for idx, name in classes.items():
            if isinstance(idx, bool) or not isinstance(idx, int):
                raise TypeError(f"Class index must be an int; got {type(idx).__name__}.")
            _require_non_empty_str(name, f"Class name for index {idx}")
            if name in seen_names:
                raise ValueError(f"Duplicate class name {name!r} in classes mapping.")
            seen_names.add(name)
            resolved[idx] = name
        return resolved

    if isinstance(classes, (str, bytes)) or not isinstance(classes, Sequence):
        raise TypeError(f"classes must be a sequence of names or int-to-name mapping; got {type(classes).__name__}.")
    resolved = {}
    seen_names = set()
    for idx, name in enumerate(classes):
        _require_non_empty_str(name, f"Class name at index {idx}")
        if name in seen_names:
            raise ValueError(f"Duplicate class name {name!r} in classes sequence.")
        seen_names.add(name)
        resolved[idx] = name
    return resolved


@dataclass(frozen=True, slots=True)
class Regression(Label):
    """Scalar or named multi-output continuous annotation.

    Args:
        value (float | dict[str, float]): Single finite number or non-empty mapping of
            output name to finite number.
    """

    kind: ClassVar[str] = "regression"

    value: float | dict[str, float]

    def __post_init__(self) -> None:
        if isinstance(self.value, Mapping):
            if not self.value:
                raise ValueError("Regression.value mapping must not be empty.")
            normalized: dict[str, float] = {}
            for key, item in self.value.items():
                _require_non_empty_str(key, "Regression output name")
                normalized[key] = _require_finite_float(item, f"Regression.value[{key!r}]")
            object.__setattr__(self, "value", normalized)
        else:
            object.__setattr__(self, "value", _require_finite_float(self.value, "Regression.value"))

    @property
    def is_multi(self) -> bool:
        """Whether this regression stores multiple named outputs."""
        return isinstance(self.value, dict)

    def as_mapping(self, default_name: str = "value") -> dict[str, float]:
        """Return values as a shallow mapping for uniform downstream rendering.

        Args:
            default_name (str): Key used when ``value`` is a single scalar.
        """
        if isinstance(self.value, dict):
            return dict(self.value)
        _require_non_empty_str(default_name, "default_name")
        return {default_name: self.value}
