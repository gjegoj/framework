"""Multi-label target encoder supporting delimited cells or binary indicator columns."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd
import torch

from mlfw.core import ConfigError, DataError, TargetEncoder, TargetInfo
from mlfw.data.columns import (
    is_missing,
    normalize_label,
    parse_finite_float,
    read_cell,
    require_columns,
    validate_column,
    validate_columns,
)
from mlfw.data.encoders.vocabulary import ClassVocabulary, lookup_class, raise_unknown_classes, resolve_classes
from mlfw.data.registry import target_registry


def _parse_binary_indicator(raw: Any, column: str, *, context: str) -> bool:
    num = parse_finite_float(raw, column, context=context, allow_bool=True)
    if num not in (0.0, 1.0):
        raise DataError(f"{context}: binary indicator in column '{column}' must be 0 or 1, got '{raw}'.")
    return num == 1.0


@target_registry.register("multilabel")
class MultilabelEncoder(TargetEncoder):
    """Read class names from one column with explicit classes, or binary flags from a list of columns.

    With ``column: tags``, cells contain delimited names or lists. For example,
    ``classes: {0: cat, 1: dog}`` reads ``cat`` and ``dog`` in that output order.
    With ``column: [cat, dog]``, each column contains 0 or 1. Both layouts produce a
    ``float32`` multi-hot vector of shape ``(num_classes,)``.

    An empty string or list means no active labels. Missing annotations raise ``DataError``.
    For CSV blanks, set ``keep_default_na: false`` and declare missing tokens with
    ``na_values: {tags: ["NA"]}``. Add ``engine: python`` if rows may omit the final field
    so pandas distinguishes an incomplete row from an explicit blank.

    Args:
        name (str): Task key supplied by the experiment builder.
        column (str | Sequence[str] | None): Delimited label column, sequence of binary indicator columns, or ``None``
            for schema-only carry-over heads.
        classes (ClassVocabulary | None): Explicit class vocabulary (required for a single delimited column or when
            ``column`` is ``None``; optional renaming for indicator columns).
        delimiter (str): Separator for delimited string cells. Defaults to ``','``.
    """

    def __init__(
        self,
        name: str,
        column: str | Sequence[str] | None,
        *,
        classes: ClassVocabulary | None = None,
        delimiter: str = ",",
    ) -> None:
        self.name = name
        self._context = f"MultilabelEncoder '{name}'"
        if not isinstance(delimiter, str) or not delimiter:
            raise ConfigError(f"{self._context}: 'delimiter' cannot be empty.")
        self.delimiter = delimiter

        if column is None:
            if classes is None:
                raise ConfigError(f"{self._context}: explicit 'classes' is required when column is None.")
            self.column: str | tuple[str, ...] | None = None
            self.classes = resolve_classes(classes, context=self._context)
        elif isinstance(column, str):
            self.column = validate_column(column, context=self._context)
            if classes is None:
                raise ConfigError(f"{self._context}: explicit 'classes' is required for a single delimited column.")
            self.classes = resolve_classes(classes, context=self._context)
        else:
            self.column = validate_columns(column, context=self._context)
            self.classes = resolve_classes(self.column if classes is None else classes, context=self._context)
            if len(self.classes) != len(self.column):
                raise ConfigError(
                    f"{self._context}: expected one class per indicator column, "
                    f"got {len(self.classes)} classes for {len(self.column)} columns."
                )

        self._lookup = {label: index for index, label in enumerate(self.classes)}

    @property
    def has_column(self) -> bool:
        return self.column is not None

    def describe(self) -> TargetInfo:
        """Return ``TargetInfo`` for the declared vocabulary."""
        return TargetInfo(
            name=self.name,
            classes=self.classes,
            num_outputs=len(self.classes),
            has_target=self.has_column,
        )

    def _parse_labels(self, raw: Any) -> list[str]:
        if isinstance(raw, str):
            return [part.strip() for part in raw.split(self.delimiter) if part.strip()]
        items = raw if isinstance(raw, Sequence) and not isinstance(raw, bytes) else (raw,)
        labels = []
        for item in items:
            if is_missing(item):
                raise DataError(f"{self._context}: missing label in column '{self.column}'.")
            label = normalize_label(item)
            if label:
                labels.append(label)
        return labels

    def fit(self, train_frame: pd.DataFrame) -> TargetInfo:
        """Validate ``train_frame`` and return ``TargetInfo`` for the declared vocabulary."""
        if self.column is None:
            raise ConfigError(f"{self._context}: column is None; cannot read table data.")
        self.validate(train_frame)
        return self.describe()

    def validate(self, frame: pd.DataFrame) -> None:
        """Verify columns and every row's labels or numeric indicator values."""
        if self.column is None:
            raise ConfigError(f"{self._context}: column is None; cannot read table data.")
        if isinstance(self.column, str):
            require_columns(frame, (self.column,), context=self._context)
            unknown = {
                label
                for raw in frame[self.column].tolist()
                for label in self._parse_labels(raw)
                if label not in self._lookup
            }
            if unknown:
                raise_unknown_classes(unknown, classes=self.classes, column=self.column, context=self._context)
            return

        require_columns(frame, self.column, context=self._context)
        for col in self.column:
            for raw in frame[col].tolist():
                _parse_binary_indicator(raw, col, context=self._context)

    def load(self, row: Mapping[str, Any]) -> list[str]:
        """Read active label names from ``row``."""
        if self.column is None:
            raise ConfigError(f"{self._context}: column is None; cannot read table data.")
        if isinstance(self.column, str):
            return self._parse_labels(read_cell(row, self.column, context=self._context))

        return [
            label
            for col, label in zip(self.column, self.classes, strict=True)
            if _parse_binary_indicator(read_cell(row, col, context=self._context), col, context=self._context)
        ]

    def encode(self, value: Any) -> torch.Tensor:
        """Encode active label names into a ``float32`` multi-hot vector."""
        if self.column is None:
            raise ConfigError(f"{self._context}: column is None; cannot read table data.")
        vector = torch.zeros(len(self.classes), dtype=torch.float32)
        for label in value:
            idx = lookup_class(label, self._lookup, context=self._context)
            vector[idx] = 1.0
        return vector
