"""Multi-label target encoder supporting delimited cells or binary indicator columns."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
import torch

from mlfw.core import ConfigError, DataError, TargetInfo
from mlfw.data.encoders.base import (
    ClassVocabulary,
    TargetEncoder,
    build_class_lookup,
    is_missing,
    normalize_label,
    read_required_cell,
    require_columns,
    resolve_classes,
    target_registry,
    validate_column,
)


def _parse_delimited_cell(raw: Any, *, delimiter: str) -> list[str]:
    if is_missing(raw):
        return []
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        return [normalize_label(item) for item in raw if normalize_label(item)]
    return [part.strip() for part in str(raw).split(delimiter) if part.strip()]


@target_registry.register("multilabel")
class MultilabelEncoder(TargetEncoder):
    """Encodes multi-label annotations into ``float32`` multi-hot vectors of shape ``(num_classes,)``.

    Supports two table layouts:
    - A single delimited column (``column: "tags"``), where ``classes`` must be declared explicitly.
    - Binary indicator columns (``column: ["indoor", "night"]``), whose column names serve as the
      explicit vocabulary (optionally renamed via ``classes``).

    Args:
        name (str): Task name injected by the registry.
        column (str | Sequence[str]): Delimited label column or sequence of binary indicator columns.
        classes (Sequence[str] | Mapping[int, str] | str | Path | None): Explicit class vocabulary
            (required for a single delimited column; optional renaming for indicator columns).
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
        context = f"MultilabelEncoder '{name}'"
        if not isinstance(delimiter, str) or not delimiter:
            raise ConfigError(f"{context}: 'delimiter' cannot be empty.")
        self.name = name
        self.delimiter = delimiter

        if isinstance(column, str):
            self._single_column: str | None = validate_column(column, context=context)
            self._indicator_columns: tuple[str, ...] = ()
            if classes is None:
                raise ConfigError(f"{context}: explicit 'classes' is required for a single delimited column.")
            self._classes = resolve_classes(classes, context=context)
        else:
            cols = tuple(validate_column(col, context=context) for col in column)
            if not cols:
                raise ConfigError(f"{context}: column sequence cannot be empty.")
            if len(set(cols)) != len(cols):
                raise ConfigError(f"{context}: indicator columns contain duplicates.")
            self._single_column = None
            self._indicator_columns = cols
            if classes is not None:
                resolved = resolve_classes(classes, context=context)
                if len(resolved) != len(cols):
                    raise ConfigError(
                        f"{context}: explicit classes count ({len(resolved)}) "
                        f"must match indicator columns count ({len(cols)}).",
                    )
                self._classes = resolved
            else:
                self._classes = resolve_classes(cols, context=context)

        self._lookup = build_class_lookup(self._classes)

    def fit(self, train_frame: pd.DataFrame) -> TargetInfo:
        """Validate ``train_frame`` and return ``TargetInfo`` for the declared vocabulary."""
        self.validate(train_frame)
        return TargetInfo(
            name=self.name,
            class_names=self._classes,
            num_outputs=len(self._classes),
        )

    def validate(self, frame: pd.DataFrame) -> None:
        """Verify columns and every row's labels or numeric indicator values."""
        context = f"MultilabelEncoder '{self.name}'"
        if self._indicator_columns:
            require_columns(frame, self._indicator_columns, context=context)
            for col in self._indicator_columns:
                for raw in frame[col].tolist():
                    self._parse_indicator(raw, col)
            return

        assert self._single_column is not None
        require_columns(frame, (self._single_column,), context=context)
        unknown: set[str] = set()
        for raw in frame[self._single_column].tolist():
            for label in _parse_delimited_cell(raw, delimiter=self.delimiter):
                if label not in self._lookup:
                    unknown.add(label)
        if unknown:
            sample = ", ".join(repr(item) for item in sorted(unknown)[:5])
            suffix = ", ..." if len(unknown) > 5 else ""
            raise DataError(
                f"{context}: unknown label(s) {sample}{suffix} in column '{self._single_column}'; "
                f"expected one of {list(self._classes)}.",
            )

    def load(self, row: Mapping[str, Any]) -> list[str]:
        """Read active label names from ``row``."""
        if self._indicator_columns:
            active: list[str] = []
            for col, label in zip(self._indicator_columns, self._classes, strict=True):
                raw = read_required_cell(row, col, context=f"MultilabelEncoder '{self.name}'")
                if self._parse_indicator(raw, col) > 0.0:
                    active.append(label)
            return active

        assert self._single_column is not None
        if self._single_column not in row:
            raise ConfigError(f"MultilabelEncoder '{self.name}': column '{self._single_column}' not found in row.")
        return _parse_delimited_cell(row[self._single_column], delimiter=self.delimiter)

    def encode(self, value: Any) -> torch.Tensor:
        """Encode active label names (or indices) into a ``float32`` multi-hot vector."""
        vector = torch.zeros(len(self._classes), dtype=torch.float32)
        for label in value:
            idx = self._lookup.get(label)
            if idx is None:
                raise DataError(
                    f"MultilabelEncoder '{self.name}': unknown label '{label}'; expected one of {list(self._classes)}.",
                )
            vector[idx] = 1.0
        return vector

    def _parse_indicator(self, raw: Any, col: str) -> float:
        context = f"MultilabelEncoder '{self.name}'"
        if is_missing(raw):
            raise DataError(f"{context}: missing value in column '{col}'.")
        try:
            num = float(raw)
        except (TypeError, ValueError) as exc:
            raise DataError(f"{context}: non-numeric indicator '{raw}' in '{col}'.") from exc
        if not np.isfinite(num):
            raise DataError(f"{context}: non-finite indicator '{raw}' in '{col}'.")
        return num
