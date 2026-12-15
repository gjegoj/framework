"""Closed-set class label target encoder backed by an explicit class vocabulary."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd
import torch

from mlfw.core import DataError, TargetInfo
from mlfw.data.encoders.base import (
    TargetEncoder,
    is_missing,
    normalize_label,
    read_cell,
    require_columns,
    target_registry,
    validate_column,
    validate_ignore_index,
)
from mlfw.data.encoders.vocabulary import (
    ClassVocabulary,
    build_class_lookup,
    lookup_class,
    raise_unknown_classes,
    resolve_classes,
)


@target_registry.register("label")
class LabelEncoder(TargetEncoder):
    """Encodes closed-set class labels into ``int64`` indices against an explicit vocabulary.

    Cells may contain either a declared class name or its integer index. Missing cells map to ``ignore_index`` when
    set, or raise ``DataError`` when ``ignore_index`` is ``None``.

    Args:
        name (str): Task key supplied by the experiment builder.
        column (str): Table column containing class labels.
        classes (ClassVocabulary): Ordered class names, contiguous ``0..N-1`` index mapping, or path to a ``.txt`` file
            with one class name per line.
        ignore_index (int | None): Index emitted for missing cells; ``None`` forbids missing labels with a
            ``DataError``. Defaults to ``None``.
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
        self._lookup = build_class_lookup(self.classes, context=self._context)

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
        idx = lookup_class(normalize_label(value), self._lookup, classes=self.classes, context=self._context)
        return torch.tensor(idx, dtype=torch.long)

    def _raise_missing(self) -> None:
        raise DataError(
            f"{self._context}: missing label in column '{self.column}'; "
            "set ignore_index (e.g., -100) to ignore missing labels.",
        )
