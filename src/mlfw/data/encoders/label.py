"""Closed-set class label target encoder backed by an explicit class vocabulary."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd
import torch

from mlfw.core import ConfigError, DataError, TargetInfo
from mlfw.data.encoders.base import (
    ClassVocabulary,
    TargetEncoder,
    build_class_lookup,
    is_missing,
    normalize_label,
    require_columns,
    resolve_classes,
    target_registry,
    validate_column,
)


@target_registry.register("label")
class LabelEncoder(TargetEncoder):
    """Encodes closed-set class labels into ``int64`` indices against an explicit vocabulary.

    Cells may contain either a declared class name or its integer index. Missing cells map to
    ``ignore_index`` when set, or raise ``DataError`` when ``ignore_index`` is ``None``.

    Args:
        name (str): Task name injected by the registry.
        column (str): Table column containing class labels.
        classes (Sequence[str] | Mapping[int, str] | str | Path): Ordered class names, contiguous
            ``0..N-1`` index mapping, or path to a file with one class name per line.
        ignore_index (int | None): Index emitted for missing cells; ``None`` forbids missing labels
            with a ``DataError``. Defaults to ``None``.
    """

    def __init__(
        self,
        name: str,
        column: str,
        *,
        classes: ClassVocabulary,
        ignore_index: int | None = None,
    ) -> None:
        context = f"LabelEncoder '{name}'"
        self.name = name
        self.column = validate_column(column, context=context)
        if ignore_index is not None and (isinstance(ignore_index, bool) or not isinstance(ignore_index, int)):
            raise ConfigError(f"{context}: 'ignore_index' must be an int or None, got {ignore_index!r}.")
        self.ignore_index = ignore_index
        self._classes = resolve_classes(classes, context=context)
        self._lookup = build_class_lookup(self._classes)

    def fit(self, train_frame: pd.DataFrame) -> TargetInfo:
        """Validate ``train_frame`` against the declared vocabulary and return ``TargetInfo``."""
        self.validate(train_frame)
        return TargetInfo(
            name=self.name,
            class_names=self._classes,
            ignore_index=self.ignore_index,
        )

    def validate(self, frame: pd.DataFrame) -> None:
        """Verify every cell in ``frame[self.column]`` belongs to the declared vocabulary."""
        context = f"LabelEncoder '{self.name}'"
        require_columns(frame, (self.column,), context=context)

        unknown: set[str] = set()
        for raw in frame[self.column].tolist():
            if is_missing(raw):
                if self.ignore_index is None:
                    raise DataError(
                        f"{context}: missing label in column '{self.column}'; "
                        "set ignore_index (e.g., -100) to ignore missing labels.",
                    )
                continue
            label = normalize_label(raw)
            if label not in self._lookup:
                unknown.add(label)

        if unknown:
            sample = ", ".join(repr(item) for item in sorted(unknown)[:5])
            suffix = ", ..." if len(unknown) > 5 else ""
            raise DataError(
                f"{context}: unknown class(es) {sample}{suffix} in column '{self.column}'; "
                f"expected one of {list(self._classes)}.",
            )

    def load(self, row: Mapping[str, Any]) -> Any:
        """Read the raw label cell from ``row``."""
        if self.column not in row:
            raise ConfigError(f"LabelEncoder '{self.name}': column '{self.column}' not found in row.")
        return row[self.column]

    def encode(self, value: Any) -> torch.Tensor:
        """Encode one label cell into a scalar ``int64`` tensor."""
        if is_missing(value):
            if self.ignore_index is None:
                raise DataError(
                    f"LabelEncoder '{self.name}': missing label in column '{self.column}'; "
                    "set ignore_index (e.g., -100) to ignore missing labels.",
                )
            return torch.tensor(self.ignore_index, dtype=torch.long)
        label = normalize_label(value)
        idx = self._lookup.get(label)
        if idx is None:
            raise DataError(
                f"LabelEncoder '{self.name}': unknown class '{label}'; expected one of {list(self._classes)}.",
            )
        return torch.tensor(idx, dtype=torch.long)
