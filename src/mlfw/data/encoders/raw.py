"""Raw table-cell input encoder for transform-only auxiliary scalars, flags, and metadata."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

from mlfw.core import InputEncoder, InputInfo, Modality
from mlfw.data.columns import read_cell, require_column_values, validate_column
from mlfw.data.encoders.base import input_registry


@input_registry.register("raw")
class RawEncoder(InputEncoder):
    """Reads an arbitrary cell value (scalar, string, flag, etc.) from a table column as-is.

    Args:
        column (str): Table column name.
        allow_missing (bool): Whether missing/NA cells are returned as ``None`` instead of raising ``DataError``.
            Defaults to ``False``.
    """

    def __init__(self, column: str, *, allow_missing: bool = False) -> None:
        self._context = "RawEncoder"
        self.column = validate_column(column, context=self._context)
        self.allow_missing = allow_missing

    def describe(self, name: str) -> InputInfo:
        """Describe this input stream as ``Modality.TABULAR``."""
        return InputInfo(name=name, modality=Modality.TABULAR)

    def validate(self, frame: pd.DataFrame) -> None:
        require_column_values(frame, self.column, context=self._context, allow_missing=self.allow_missing)

    def load(self, row: Mapping[str, Any]) -> Any:
        """Read ``row[self.column]`` preserving its Python type."""
        return read_cell(row, self.column, context=self._context, allow_missing=self.allow_missing)
