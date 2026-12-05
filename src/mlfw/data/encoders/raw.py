"""Raw table-cell input encoder for transform-only auxiliary scalars, flags, and metadata."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from mlfw.core import ConfigError, InputEncoder, InputInfo, Modality
from mlfw.data.encoders.base import input_registry, is_missing, read_required_cell, validate_column


@input_registry.register("raw")
class RawEncoder(InputEncoder):
    """Reads an arbitrary cell value (scalar, string, flag, etc.) from a table column as-is.

    Args:
        column (str): Table column name.
        allow_missing (bool): Whether missing/NA cells are returned as ``None`` instead of raising
            ``DataError``. Defaults to ``False``.
    """

    def __init__(self, column: str, *, allow_missing: bool = False) -> None:
        self.column = validate_column(column, context="RawEncoder")
        self.allow_missing = allow_missing

    def describe(self, name: str) -> InputInfo:
        """Describe this input stream as ``Modality.TABULAR``."""
        return InputInfo(name=name, modality=Modality.TABULAR)

    def load(self, row: Mapping[str, Any]) -> Any:
        """Read ``row[self.column]`` preserving its Python type."""
        if self.allow_missing:
            if self.column not in row:
                raise ConfigError(f"RawEncoder: column '{self.column}' not found in dataset row.")
            value = row[self.column]
            return None if is_missing(value) else value
        return read_required_cell(row, self.column, context="RawEncoder")
