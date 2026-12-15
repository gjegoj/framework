"""Table column validation and cell parsing shared by encoders, splitters and samplers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from mlfw.core import ConfigError, DataError

_FLOAT32_MAX = float(np.finfo(np.float32).max)


def validate_column(column: str, *, context: str) -> str:
    """Ensure a single column name is a non-empty string."""
    if not isinstance(column, str) or not column.strip():
        raise ConfigError(f"{context}: 'column' must be a non-empty string, got {column!r}.")
    return column


def validate_columns(columns: Sequence[str], *, context: str) -> tuple[str, ...]:
    """Preserve the declared target order and reject duplicate columns."""
    if not isinstance(columns, Sequence) or isinstance(columns, (str, bytes, bytearray)):
        raise ConfigError(f"{context}: expected an ordered sequence of column names, got {type(columns).__name__}.")
    validated = tuple(validate_column(col, context=context) for col in columns)
    if not validated:
        raise ConfigError(f"{context}: column sequence cannot be empty.")
    if len(set(validated)) != len(validated):
        raise ConfigError(f"{context}: columns contain duplicates.")
    return validated


def require_columns(frame: pd.DataFrame, columns: Sequence[str], *, context: str) -> None:
    """Verify every expected column exists on ``frame`` or raise ``ConfigError``."""
    missing = [col for col in columns if col not in frame.columns]
    if missing:
        raise ConfigError(f"{context}: column(s) {missing} not found in table columns {list(frame.columns)}.")


def require_column_values(
    frame: pd.DataFrame, column: str, *, context: str, allow_missing: bool = False
) -> pd.Series[Any]:
    """Return a required column, rejecting missing values unless explicitly allowed."""
    require_columns(frame, (column,), context=context)
    values = frame[column]
    if not allow_missing and values.isna().any():
        raise DataError(f"{context}: missing values in column '{column}'.")
    return values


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
