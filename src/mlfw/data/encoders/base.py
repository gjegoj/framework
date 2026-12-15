"""Shared column validation, cell parsing, image decoding, and encoder registries."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch

from mlfw.core import CATALOG, Category, ConfigError, DataError, InputEncoder, Registry, TargetEncoder

_FLOAT32_MAX = float(np.finfo(np.float32).max)


def validate_column(column: str, *, context: str) -> str:
    """Ensure a single column name is a non-empty string."""
    if not isinstance(column, str) or not column.strip():
        raise ConfigError(f"{context}: 'column' must be a non-empty string, got {column!r}.")
    return column


def validate_columns(columns: Sequence[str], *, context: str, unique: bool = False) -> tuple[str, ...]:
    """Ensure a sequence of column names is non-empty, valid, and optionally duplicate-free."""
    if isinstance(columns, (str, bytes, bytearray)):
        raise ConfigError(f"{context}: expected a sequence of column names, got {type(columns).__name__}.")
    validated = tuple(validate_column(col, context=context) for col in columns)
    if not validated:
        raise ConfigError(f"{context}: column sequence cannot be empty.")
    if unique and len(set(validated)) != len(validated):
        raise ConfigError(f"{context}: columns contain duplicates.")
    return validated


def validate_ignore_index(ignore_index: int | None, *, context: str) -> int | None:
    """Ensure ``ignore_index`` is either ``None`` or a plain integer (not ``bool``)."""
    if ignore_index is not None and type(ignore_index) is not int:
        raise ConfigError(f"{context}: 'ignore_index' must be an int or None, got {ignore_index!r}.")
    return ignore_index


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


def require_columns(frame: pd.DataFrame, columns: Sequence[str], *, context: str) -> None:
    """Verify every expected column exists on ``frame`` or raise ``ConfigError``."""
    missing = [col for col in columns if col not in frame.columns]
    if missing:
        raise ConfigError(f"{context}: column(s) {missing} not found in table columns {list(frame.columns)}.")


def read_cell(row: Mapping[str, Any], column: str, *, context: str, allow_missing: bool = False) -> Any:
    """Read ``row[column]``, raising ``ConfigError`` on missing column and ``DataError`` on NA unless allowed."""
    if column not in row:
        raise ConfigError(f"{context}: column '{column}' not found in dataset row.")
    value = row[column]
    if is_missing(value):
        if allow_missing:
            return None
        raise DataError(f"{context}: missing value in column '{column}'.")
    return value


def parse_finite_float(
    raw: Any,
    column: str,
    *,
    context: str,
    allow_bool: bool = False,
    check_float32: bool = False,
) -> float:
    """Parse one numeric cell into a finite ``float``, rejecting missing, non-numeric, and out-of-range values."""
    if is_missing(raw):
        raise DataError(f"{context}: missing value in column '{column}'.")
    if not allow_bool and isinstance(raw, bool):
        raise DataError(f"{context}: boolean value '{raw}' in numeric column '{column}'.")
    try:
        num = float(raw)
    except (TypeError, ValueError) as exc:
        raise DataError(f"{context}: non-numeric value '{raw}' in column '{column}'.") from exc
    if not np.isfinite(num):
        raise DataError(f"{context}: non-finite value '{raw}' in column '{column}'.")
    if check_float32 and abs(num) > _FLOAT32_MAX:
        raise DataError(f"{context}: value '{raw}' in column '{column}' overflows float32.")
    return num


def _resolve_path(raw_path: Any, root_dir: Path | None) -> Path:
    candidate = Path(str(raw_path))
    return candidate if candidate.is_absolute() or root_dir is None else root_dir / candidate


def load_image_cell(
    row: Mapping[str, Any],
    column: str,
    *,
    root_dir: Path | None,
    flags: int,
    context: str,
) -> np.ndarray[Any, Any]:
    """Read an image path cell from ``row`` and decode it via ``cv2.imread(..., flags)``."""
    raw_path = read_cell(row, column, context=context)
    path = _resolve_path(raw_path, root_dir)
    image = cv2.imread(str(path), flags)
    if image is None:
        if not path.exists():
            raise DataError(f"{context}: file does not exist: '{path}'.")
        raise DataError(f"{context}: Could not decode image file: '{path}'.")
    return image


def single_threaded_cv2(worker_id: int) -> None:
    """Disable OpenCV's internal thread pool inside DataLoader workers to avoid thread contention."""
    del worker_id
    cv2.setNumThreads(0)


def to_contiguous_tensor(value: Any, *, dtype: torch.dtype | None = None) -> torch.Tensor:
    """Convert tensors or negative-stride NumPy views (from flip augmentations) to PyTorch tensors."""
    if isinstance(value, torch.Tensor):
        tensor = value
    elif isinstance(value, np.ndarray):
        tensor = torch.as_tensor(np.ascontiguousarray(value))
    else:
        tensor = torch.as_tensor(value)
    return tensor.to(dtype=dtype) if dtype is not None else tensor


TARGET_PARAMS = ("name",)

input_registry: Registry[InputEncoder] = CATALOG.registry(Category.INPUTS)
target_registry: Registry[TargetEncoder] = CATALOG.registry(Category.TARGETS, injected_params=TARGET_PARAMS)
