"""Shared validation, vocabulary resolution, image decoding, and encoder registries."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch

from mlfw.core import (
    CATALOG,
    Category,
    ConfigError,
    DataError,
    InputEncoder,
    Registry,
    TargetEncoder,
)

type ClassVocabulary = Sequence[str] | Mapping[int, str] | str | Path


def validate_column(column: str, *, context: str) -> str:
    """Ensure a single column name is a non-empty string."""
    if not isinstance(column, str) or not column.strip():
        raise ConfigError(f"{context}: 'column' must be a non-empty string, got {column!r}.")
    return column


def is_missing(value: Any) -> bool:
    """Return True when a table cell represents NA/null without choking on containers."""
    if value is None:
        return True
    if isinstance(value, (list, tuple, dict, set, np.ndarray)):
        return False
    return bool(pd.isna(value))


def normalize_label(raw: Any) -> str:
    """Normalize a non-missing label cell to a stripped string (converting whole floats like ``1.0`` to ``'1'``)."""
    if isinstance(raw, float) and raw.is_integer():
        return str(int(raw))
    return str(raw).strip()


def _load_classes_from_file(path: Path, *, context: str) -> list[str]:
    if not path.is_file():
        raise DataError(f"{context}: class file does not exist or is not a file: '{path}'.")
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise DataError(f"{context}: failed to read class file '{path}': {exc}") from exc
    return [line.strip() for line in text.splitlines() if line.strip()]


def _extract_mapping_classes(mapping: Mapping[Any, Any], *, context: str) -> list[str]:
    by_index: dict[int, str] = {}
    for raw_key, raw_name in mapping.items():
        if isinstance(raw_key, bool):
            raise ConfigError(f"{context}: class mapping key cannot be a boolean, got {raw_key!r}.")
        if isinstance(raw_key, int):
            idx = raw_key
        elif isinstance(raw_key, str) and raw_key.strip().isdecimal():
            idx = int(raw_key.strip())
        else:
            raise ConfigError(f"{context}: class mapping keys must be non-negative integers, got {raw_key!r}.")
        if idx in by_index:
            raise ConfigError(f"{context}: duplicate class index {idx} in class mapping.")
        by_index[idx] = str(raw_name).strip()
    if not by_index:
        raise ConfigError(f"{context}: classes cannot be empty.")
    expected = list(range(len(by_index)))
    if sorted(by_index) != expected:
        raise ConfigError(
            f"{context}: class mapping indices must be contiguous 0..{len(by_index) - 1}, got {sorted(by_index)}.",
        )
    return [by_index[i] for i in expected]


def _extract_class_names(classes: ClassVocabulary, *, context: str) -> list[str]:
    if isinstance(classes, str):
        stripped = classes.strip()
        if not stripped:
            raise ConfigError(f"{context}: class file path cannot be empty.")
        return _load_classes_from_file(Path(stripped), context=context)
    if isinstance(classes, Path):
        return _load_classes_from_file(classes, context=context)
    if isinstance(classes, Mapping):
        return _extract_mapping_classes(classes, context=context)
    if isinstance(classes, Sequence) and not isinstance(classes, (bytes, bytearray)):
        return [str(name).strip() for name in classes]
    raise ConfigError(
        f"{context}: classes must be a sequence, index mapping, or file path, got {type(classes).__name__}.",
    )


def resolve_classes(classes: ClassVocabulary, *, context: str) -> tuple[str, ...]:
    """Resolve an explicit class vocabulary from a list, ``{index: name}`` mapping, or text file.

    Args:
        classes (Sequence[str] | Mapping[int, str] | str | Path): Ordered class names, contiguous
            ``0..N-1`` index mapping, or path to a file with one class name per line.
        context (str): Caller prefix for error messages.

    Returns:
        tuple[str, ...]: Stripped, unique class names ordered by class index.

    Raises:
        ConfigError: If the specification is empty, has blank/duplicate names, non-contiguous indices,
            or a class name spelling a different class's index.
        DataError: If a class file does not exist or cannot be read.
    """
    names = _extract_class_names(classes, context=context)
    if not names:
        raise ConfigError(f"{context}: classes cannot be empty.")
    if any(not name for name in names):
        raise ConfigError(f"{context}: class names cannot be empty.")
    if len(set(names)) != len(names):
        raise ConfigError(f"{context}: classes contain duplicates.")
    ambiguous = [f"{idx}: {name!r}" for idx, name in enumerate(names) if name.isdecimal() and int(name) != idx]
    if ambiguous:
        raise ConfigError(
            f"{context}: class name cannot spell another class's index ({', '.join(ambiguous)}).",
        )
    return tuple(names)


def build_class_lookup(classes: tuple[str, ...]) -> dict[str, int]:
    """Map both class names and their stringified indices (``'0'``, ``'1'``, ...) to class indices."""
    return {name: idx for idx, name in enumerate(classes)} | {str(idx): idx for idx in range(len(classes))}


def require_columns(frame: pd.DataFrame, columns: Sequence[str], *, context: str) -> None:
    """Verify every expected column exists on ``frame`` or raise ``ConfigError``."""
    missing = [col for col in columns if col not in frame.columns]
    if missing:
        raise ConfigError(f"{context}: column(s) {missing} not found in table columns {list(frame.columns)}.")


def read_required_cell(row: Mapping[str, Any], column: str, *, context: str) -> Any:
    """Read a non-missing cell from ``row[column]``, distinguishing schema vs row errors."""
    if column not in row:
        raise ConfigError(f"{context}: column '{column}' not found in dataset row.")
    value = row[column]
    if is_missing(value):
        raise DataError(f"{context}: missing value in column '{column}'.")
    return value


def resolve_path(raw_path: Any, root_dir: Path | None) -> Path:
    """Join a relative path with ``root_dir`` without touching the filesystem."""
    candidate = Path(str(raw_path))
    return candidate if candidate.is_absolute() or root_dir is None else root_dir / candidate


def single_threaded_cv2(worker_id: int) -> None:
    """Disable OpenCV's internal thread pool inside DataLoader workers to avoid thread contention."""
    del worker_id
    cv2.setNumThreads(0)


def load_uint8_image(path: Path, *, mode: str, context: str = "Image") -> np.ndarray[Any, Any]:
    """Decode an image file via OpenCV into a uint8 NumPy array (``RGB`` or ``L``).

    Args:
        path (Path): Image file path.
        mode (str): Color mode, ``'RGB'`` or ``'L'``.
        context (str): Caller prefix for error messages.

    Returns:
        np.ndarray[Any, Any]: Decoded uint8 image array.
    """
    if mode == "L":
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    elif mode == "RGB":
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        image = None if bgr is None else cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    else:
        raise ConfigError(f"{context}: unsupported image color mode '{mode}'; expected 'RGB' or 'L'.")
    if image is None:
        if not path.exists():
            raise DataError(f"{context}: file does not exist: '{path}'.")
        raise DataError(f"{context}: Could not decode image file: '{path}'.")
    return image


def to_contiguous_tensor(value: Any, *, dtype: torch.dtype | None = None) -> torch.Tensor:
    """Convert tensors or negative-stride NumPy views (from flip augmentations) to PyTorch tensors."""
    if isinstance(value, torch.Tensor):
        tensor = value
    elif isinstance(value, np.ndarray):
        tensor = torch.as_tensor(np.ascontiguousarray(value))
    else:
        tensor = torch.as_tensor(value)
    return tensor.to(dtype=dtype) if dtype is not None else tensor


input_registry: Registry[InputEncoder] = CATALOG.registry(Category.INPUTS)
target_registry: Registry[TargetEncoder] = CATALOG.registry(Category.TARGETS, injected_params=("name",))
