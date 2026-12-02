"""Multi-label target encoder supporting delimited cells or binary indicator columns."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd
import torch

from mlfw.core import ConfigError, DataError, TargetInfo
from mlfw.data.encoders.base import TargetEncoder, is_missing, read_required_cell, require_columns, target_registry


def _parse_delimited_cell(raw: Any, *, delimiter: str) -> list[str]:
    if is_missing(raw):
        return []
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        return [str(item).strip() for item in raw if str(item).strip()]
    return [part.strip() for part in str(raw).split(delimiter) if part.strip()]


@target_registry.register("multilabel")
class MultilabelEncoder(TargetEncoder):
    """Encodes multi-label annotations into `float32` multi-hot vectors of shape `(num_classes,)`."""

    def __init__(
        self,
        name: str,
        column: str | Sequence[str],
        *,
        delimiter: str = ",",
        classes: Sequence[str] | None = None,
    ) -> None:
        if not delimiter:
            raise ConfigError(f"MultilabelEncoder '{name}': 'delimiter' cannot be empty.")
        self.name = name
        self.delimiter = delimiter
        self._explicit_classes = tuple(str(c) for c in classes) if classes is not None else None
        if self._explicit_classes is not None and not self._explicit_classes:
            raise ConfigError(f"MultilabelEncoder '{name}': explicit classes cannot be empty.")
        if self._explicit_classes is not None and len(set(self._explicit_classes)) != len(self._explicit_classes):
            raise ConfigError(f"MultilabelEncoder '{name}': explicit classes contain duplicates.")

        if isinstance(column, str):
            self._single_column: str | None = column
            self._indicator_columns: tuple[str, ...] = ()
        else:
            cols = tuple(column)
            if not cols:
                raise ConfigError(f"MultilabelEncoder '{name}': column sequence cannot be empty.")
            if len(set(cols)) != len(cols):
                raise ConfigError(f"MultilabelEncoder '{name}': indicator columns contain duplicates.")
            self._single_column = None
            self._indicator_columns = cols

        self._classes: tuple[str, ...] = ()
        self._class_to_idx: dict[str, int] = {}

    def fit(self, train_frame: pd.DataFrame) -> TargetInfo:
        """Resolve class vocabulary from `train_frame` or binary indicator column names."""
        if self._indicator_columns:
            resolved = self._fit_indicator_columns(train_frame)
        else:
            resolved = self._fit_delimited_column(train_frame)

        self._classes = resolved
        self._class_to_idx = {label: idx for idx, label in enumerate(resolved)}
        return TargetInfo(
            name=self.name,
            class_names=resolved,
            num_outputs=len(resolved),
        )

    def load(self, row: Mapping[str, Any]) -> list[str]:
        """Read row into active class names before encoding to a multi-hot tensor."""
        if not self._classes:
            raise ConfigError(f"MultilabelEncoder '{self.name}' must be fitted before loading rows.")

        if self._indicator_columns:
            active: list[str] = []
            for col, label in zip(self._indicator_columns, self._classes, strict=True):
                raw = read_required_cell(row, col, context=f"MultilabelEncoder '{self.name}'")
                try:
                    if float(raw) > 0.0:
                        active.append(label)
                except (TypeError, ValueError) as exc:
                    raise DataError(
                        f"MultilabelEncoder '{self.name}': non-numeric indicator '{raw}' in '{col}'.",
                    ) from exc
            return active

        if self._single_column is None or self._single_column not in row:
            raise ConfigError(f"MultilabelEncoder '{self.name}': column '{self._single_column}' not found in row.")
        return _parse_delimited_cell(row[self._single_column], delimiter=self.delimiter)

    def encode(self, value: Any) -> torch.Tensor:
        """Encode active label names into a `float32` multi-hot vector."""
        if not self._classes:
            raise ConfigError(f"MultilabelEncoder '{self.name}' must be fitted before encoding.")
        vector = torch.zeros(len(self._classes), dtype=torch.float32)
        for label in value:
            idx = self._class_to_idx.get(label)
            if idx is None:
                raise DataError(
                    f"MultilabelEncoder '{self.name}': unknown label '{label}'; expected one of {list(self._classes)}.",
                )
            vector[idx] = 1.0
        return vector

    def _fit_indicator_columns(self, train_frame: pd.DataFrame) -> tuple[str, ...]:
        require_columns(train_frame, self._indicator_columns, context=f"MultilabelEncoder '{self.name}'")
        if self._explicit_classes is None:
            return self._indicator_columns
        if len(self._explicit_classes) != len(self._indicator_columns):
            raise ConfigError(
                f"MultilabelEncoder '{self.name}': explicit classes count ({len(self._explicit_classes)}) "
                f"must match indicator columns count ({len(self._indicator_columns)}).",
            )
        return self._explicit_classes

    def _fit_delimited_column(self, train_frame: pd.DataFrame) -> tuple[str, ...]:
        if self._single_column is None:
            raise ConfigError(f"MultilabelEncoder '{self.name}': missing source column.")
        require_columns(train_frame, (self._single_column,), context=f"MultilabelEncoder '{self.name}'")
        if self._explicit_classes is not None:
            return self._explicit_classes

        discovered: set[str] = set()
        for raw in train_frame[self._single_column].tolist():
            discovered.update(_parse_delimited_cell(raw, delimiter=self.delimiter))
        if not discovered:
            raise DataError(
                f"MultilabelEncoder '{self.name}': no labels discovered in column '{self._single_column}'.",
            )
        return tuple(sorted(discovered))
