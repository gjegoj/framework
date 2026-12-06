"""Text input encoder reading non-empty text strings from table columns."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from mlfw.core import InputEncoder, InputInfo, Modality
from mlfw.data.encoders.base import input_registry, read_cell, validate_column


@input_registry.register("text")
class TextEncoder(InputEncoder):
    """Reads caption or document strings from a table column.

    Args:
        column (str): Table column containing text values.
    """

    def __init__(self, column: str) -> None:
        self._context = "TextEncoder"
        self.column = validate_column(column, context=self._context)

    def describe(self, name: str) -> InputInfo:
        """Describe this input stream as ``Modality.TEXT``."""
        return InputInfo(name=name, modality=Modality.TEXT)

    def load(self, row: Mapping[str, Any]) -> str:
        """Read ``row[self.column]`` as a string, refusing missing values."""
        return str(read_cell(row, self.column, context=self._context))
