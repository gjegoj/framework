"""Closed-set class label target encoder backed by an explicit class vocabulary."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd
import torch

from mlfw.core import ConfigError, DataError, TargetEncoder, TargetInfo
from mlfw.data.columns import is_missing, normalize_label, read_cell, require_columns, validate_column
from mlfw.data.encoders.base import validate_ignore_index
from mlfw.data.encoders.vocabulary import ClassVocabulary, lookup_class, raise_unknown_classes, resolve_classes
from mlfw.data.registry import target_registry


@target_registry.register("label")
class LabelEncoder(TargetEncoder):
    """Match cells to declared class names. Mapping keys specify output indices.

    Both ``classes: [cat, dog]`` and ``classes: {0: cat, 1: dog}`` read ``cat`` and ``dog``
    and emit ``int64`` indices 0 and 1. For a column containing 0 and 1, declare
    ``classes: ["0", "1"]``. Read the column as a string to preserve signs or leading zeros.

    Args:
        name (str): Task key supplied by the experiment builder.
        column (str): Table column containing class labels.
        classes (ClassVocabulary): Ordered class names, contiguous ``0..N-1`` index mapping, or path to a ``.txt`` file
            with one class name per line.
        ignore_index (int | None): Index outside the class range for missing cells. By default missing labels
            raise ``DataError``.
    """

    def __init__(
        self,
        name: str,
        column: str,
        *,
        classes: ClassVocabulary,
        ignore_index: int | None = None,
    ) -> None:
        self.name = name
        self._context = f"LabelEncoder '{name}'"
        self.column = validate_column(column, context=self._context)
        self.ignore_index = validate_ignore_index(ignore_index, context=self._context)
        self.classes = resolve_classes(classes, context=self._context)
        if self.ignore_index is not None and 0 <= self.ignore_index < len(self.classes):
            raise ConfigError(
                f"{self._context}: ignore_index={self.ignore_index} conflicts with class "
                f"{self.classes[self.ignore_index]!r}. Choose an unused index such as -100."
            )
        self._lookup = {label: index for index, label in enumerate(self.classes)}

    def fit(self, train_frame: pd.DataFrame) -> TargetInfo:
        """Validate ``train_frame`` against the declared vocabulary and return ``TargetInfo``."""
        self.validate(train_frame)
        return TargetInfo(
            name=self.name,
            classes=self.classes,
            ignore_index=self.ignore_index,
        )

    def validate(self, frame: pd.DataFrame) -> None:
        """Verify every cell in ``frame[self.column]`` belongs to the declared vocabulary."""
        require_columns(frame, (self.column,), context=self._context)

        unknown: set[str] = set()
        for raw in frame[self.column].tolist():
            if is_missing(raw):
                if self.ignore_index is None:
                    self._raise_missing()
                continue
            label = normalize_label(raw)
            if label not in self._lookup:
                unknown.add(label)

        if unknown:
            raise_unknown_classes(unknown, classes=self.classes, column=self.column, context=self._context)

    def load(self, row: Mapping[str, Any]) -> Any:
        """Read the raw label cell from ``row``."""
        return read_cell(row, self.column, context=self._context, allow_missing=True)

    def encode(self, value: Any) -> torch.Tensor:
        """Encode one label cell into a scalar ``int64`` tensor."""
        if is_missing(value):
            if self.ignore_index is None:
                self._raise_missing()
            return torch.tensor(self.ignore_index, dtype=torch.long)
        idx = lookup_class(normalize_label(value), self._lookup, context=self._context)
        return torch.tensor(idx, dtype=torch.long)

    def _raise_missing(self) -> None:
        raise DataError(
            f"{self._context}: missing label in column '{self.column}'; "
            "set ignore_index (e.g., -100) to ignore missing labels.",
        )
