"""Multi-label target encoder supporting delimited cells or binary indicator columns."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd
import torch

from mlfw.core import ConfigError, DataError, TargetInfo
from mlfw.data.encoders.base import (
    TargetEncoder,
    is_missing,
    normalize_label,
    parse_finite_float,
    read_cell,
    require_columns,
    target_registry,
    validate_column,
    validate_columns,
)
from mlfw.data.encoders.vocabulary import (
    ClassVocabulary,
    build_class_lookup,
    lookup_class,
    raise_unknown_classes,
    resolve_classes,
)


def _parse_delimited_cell(raw: Any, *, delimiter: str) -> list[str]:
    if is_missing(raw):
        return []
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        return [normalize_label(item) for item in raw if normalize_label(item)]
    return [part.strip() for part in str(raw).split(delimiter) if part.strip()]


def _parse_binary_indicator(raw: Any, column: str, *, context: str) -> bool:
    num = parse_finite_float(raw, column, context=context, allow_bool=True)
    if num not in (0.0, 1.0):
        raise DataError(f"{context}: binary indicator in column '{column}' must be 0 or 1, got '{raw}'.")
    return num == 1.0


@target_registry.register("multilabel")
class MultilabelEncoder(TargetEncoder):
    """Encodes multi-label annotations into ``float32`` multi-hot vectors of shape ``(num_classes,)``.

    Supports two table layouts:
    - A single delimited column (``column: "tags"``), where ``classes`` must be declared explicitly.
    - Binary indicator columns (``column: ["indoor", "night"]``), whose column names serve as the explicit vocabulary
      (optionally renamed via ``classes``).

    Args:
        name (str): Task key supplied by the experiment builder.
        column (str | Sequence[str]): Delimited label column or sequence of binary indicator columns.
        classes (ClassVocabulary | None): Explicit class vocabulary (required for a single delimited column; optional
            renaming for indicator columns).
        delimiter (str): Separator for delimited string cells. Defaults to ``','``.
    """

    def __init__(
        self,
        name: str,
        column: str | Sequence[str],
        *,
        classes: ClassVocabulary | None = None,
        delimiter: str = ",",
    ) -> None:
        self.name = name
        self._context = f"MultilabelEncoder '{name}'"
        if not isinstance(delimiter, str) or not delimiter:
            raise ConfigError(f"{self._context}: 'delimiter' cannot be empty.")
        self.delimiter = delimiter

        if isinstance(column, str):
            self._single_column: str | None = validate_column(column, context=self._context)
            self._indicator_columns: tuple[str, ...] = ()
            if classes is None:
                raise ConfigError(f"{self._context}: explicit 'classes' is required for a single delimited column.")
            self.classes = resolve_classes(classes, context=self._context)
        else:
            cols = validate_columns(column, context=self._context, unique=True)
            self._single_column = None
            self._indicator_columns = cols
            if classes is not None:
                resolved = resolve_classes(classes, context=self._context)
                if len(resolved) != len(cols):
                    raise ConfigError(
                        f"{self._context}: explicit classes count ({len(resolved)}) "
                        f"must match indicator columns count ({len(cols)}).",
                    )
                self.classes = resolved
            else:
                self.classes = resolve_classes(cols, context=self._context)

        self._lookup = build_class_lookup(self.classes, context=self._context)

    def fit(self, train_frame: pd.DataFrame) -> TargetInfo:
        """Validate ``train_frame`` and return ``TargetInfo`` for the declared vocabulary."""
        self.validate(train_frame)
        return TargetInfo(
            name=self.name,
            classes=self.classes,
            num_outputs=len(self.classes),
        )

    def validate(self, frame: pd.DataFrame) -> None:
        """Verify columns and every row's labels or numeric indicator values."""
        if self._single_column is not None:
            require_columns(frame, (self._single_column,), context=self._context)
            unknown = {
                label
                for raw in frame[self._single_column].tolist()
                for label in _parse_delimited_cell(raw, delimiter=self.delimiter)
                if label not in self._lookup
            }
            if unknown:
                raise_unknown_classes(unknown, classes=self.classes, column=self._single_column, context=self._context)
            return

        require_columns(frame, self._indicator_columns, context=self._context)
        for col in self._indicator_columns:
            for raw in frame[col].tolist():
                _parse_binary_indicator(raw, col, context=self._context)

    def load(self, row: Mapping[str, Any]) -> list[str]:
        """Read active label names from ``row``."""
        if self._single_column is not None:
            raw = read_cell(row, self._single_column, context=self._context, allow_missing=True)
            return _parse_delimited_cell(raw, delimiter=self.delimiter)

        return [
            label
            for col, label in zip(self._indicator_columns, self.classes, strict=True)
            if _parse_binary_indicator(read_cell(row, col, context=self._context), col, context=self._context)
        ]

    def encode(self, value: Any) -> torch.Tensor:
        """Encode active label names (or indices) into a ``float32`` multi-hot vector."""
        vector = torch.zeros(len(self.classes), dtype=torch.float32)
        for label in value:
            idx = lookup_class(label, self._lookup, classes=self.classes, context=self._context)
            vector[idx] = 1.0
        return vector
