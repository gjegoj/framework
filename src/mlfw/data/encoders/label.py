"""Closed-set class label target encoder backed by an explicit class vocabulary."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd
import torch

from mlfw.core import ConfigError, DataError, TargetEncoder, TargetInfo
from mlfw.data.columns import is_missing, normalize_label, read_cell, require_columns, validate_column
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
        column (str | None): Table column containing class labels, or ``None`` for schema-only carry-over heads.
        classes (ClassVocabulary): Ordered class names, contiguous ``0..N-1`` index mapping, or path to a ``.txt`` file
            with one class name per line.
        ignore_index (int | None): Index outside the class range for missing cells. By default missing labels
            raise ``DataError``.
    """

    def __init__(
        self,
        name: str,
        column: str | None,
        *,
        classes: ClassVocabulary,
        ignore_index: int | None = None,
    ) -> None:
        self.name = name
        self._context = f"LabelEncoder '{name}'"
        self.column: str | None = None if column is None else validate_column(column, context=self._context)
        self.ignore_index = ignore_index
        self.classes = resolve_classes(classes, context=self._context)
        if self.ignore_index is not None and 0 <= self.ignore_index < len(self.classes):
            raise ConfigError(
                f"{self._context}: ignore_index={self.ignore_index} conflicts with class "
                f"{self.classes[self.ignore_index]!r}. Choose an unused index such as -100."
            )
        self._lookup = {label: index for index, label in enumerate(self.classes)}

    @property
    def has_column(self) -> bool:
        return self.column is not None

    def describe(self) -> TargetInfo:
        """Return ``TargetInfo`` for this vocabulary, dropping ``ignore_index`` when ``column`` is ``None``."""
        if self.column is None:
            return TargetInfo(name=self.name, classes=self.classes, has_target=False)
        return TargetInfo(name=self.name, classes=self.classes, ignore_index=self.ignore_index)

    def fit(self, train_frame: pd.DataFrame) -> TargetInfo:
        """Validate ``train_frame`` against the declared vocabulary and return ``TargetInfo``."""
        if self.column is None:
            raise ConfigError(f"{self._context}: column is None; cannot read table data.")
        self.validate(train_frame)
        return self.describe()

    def validate(self, frame: pd.DataFrame) -> None:
        """Verify every cell in ``frame[self.column]`` belongs to the declared vocabulary."""
        if self.column is None:
            raise ConfigError(f"{self._context}: column is None; cannot read table data.")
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
        if self.column is None:
            raise ConfigError(f"{self._context}: column is None; cannot read table data.")
        return read_cell(row, self.column, context=self._context, allow_missing=True)

    def encode(self, value: Any) -> torch.Tensor:
        """Encode one label cell into a scalar ``int64`` tensor."""
        if self.column is None:
            raise ConfigError(f"{self._context}: column is None; cannot read table data.")
        if is_missing(value):
            if self.ignore_index is None:
                self._raise_missing()
            return torch.tensor(self.ignore_index, dtype=torch.long)
        idx = lookup_class(normalize_label(value), self._lookup, context=self._context)
        return torch.tensor(idx, dtype=torch.long)

    def count_classes(self, values: Sequence[Any]) -> list[int]:
        """Count occurrences of each declared class in ``values``, skipping missing cells when ignored.

        Args:
            values (Sequence[Any]): Raw label cells aligned with ``self.column``.

        Returns:
            list[int]: Class counts ordered by ``self.classes``.

        Raises:
            ConfigError: If ``self.column`` is ``None``.
            DataError: If a cell is missing without ``ignore_index`` or not in ``self.classes``.
        """
        if self.column is None:
            raise ConfigError(f"{self._context}: column is None; cannot read table data.")
        counts = [0] * len(self.classes)
        for raw in values:
            if is_missing(raw):
                if self.ignore_index is None:
                    self._raise_missing()
                continue
            counts[lookup_class(normalize_label(raw), self._lookup, context=self._context)] += 1
        return counts

    def _raise_missing(self) -> None:
        raise DataError(
            f"{self._context}: missing label in column '{self.column}'; "
            "set ignore_index (e.g., -100) to ignore missing labels.",
        )
