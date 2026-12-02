"""Unified class label encoder supporting closed-set classification and open-set metric learning."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd
import torch

from mlfw.core import ConfigError, DataError, TargetInfo
from mlfw.data.encoders.base import TargetEncoder, is_missing, require_columns, target_registry


@target_registry.register("label")
class LabelEncoder(TargetEncoder):
    """Encodes class labels into `int64` class indices (mapping missing cells to `ignore_index`).

    When `open_set=True` (metric learning / ReID), `prepare_split` deterministically interns
    unseen evaluation labels above the learned training indices without mutating `TargetInfo`.
    """

    def __init__(
        self,
        name: str,
        column: str,
        *,
        classes: Sequence[str] | None = None,
        ignore_index: int = -100,
        open_set: bool = False,
    ) -> None:
        self.name = name
        self.column = column
        self.ignore_index = ignore_index
        self.open_set = open_set
        self._explicit_classes = tuple(str(c) for c in classes) if classes is not None else None
        if self._explicit_classes is not None:
            if not self._explicit_classes:
                raise ConfigError(f"LabelEncoder '{name}': explicit classes list cannot be empty.")
            if len(set(self._explicit_classes)) != len(self._explicit_classes):
                raise ConfigError(f"LabelEncoder '{name}': explicit classes contain duplicates.")
        self._classes: tuple[str, ...] = ()
        self._class_to_idx: dict[str, int] = {}
        self._eval_to_idx: dict[str, int] = {}

    def fit(self, train_frame: pd.DataFrame) -> TargetInfo:
        """Fit closed or learned training vocabulary strictly from `train_frame`."""
        require_columns(train_frame, (self.column,), context=f"LabelEncoder '{self.name}'")

        if self._explicit_classes is not None:
            resolved = self._explicit_classes
        else:
            unique_vals = sorted({str(val) for val in train_frame[self.column].tolist() if not is_missing(val)})
            if not unique_vals:
                raise DataError(f"LabelEncoder '{self.name}': no non-missing classes found in training split.")
            resolved = tuple(unique_vals)

        self._classes = resolved
        self._class_to_idx = {label: idx for idx, label in enumerate(resolved)}
        self._eval_to_idx = {}
        return TargetInfo(
            name=self.name,
            class_names=resolved,
            ignore_index=self.ignore_index,
            open_set=self.open_set,
        )

    def prepare_split(self, frame: pd.DataFrame) -> None:
        """Pre-register unseen labels on eval splits when `open_set=True` before workers spawn."""
        if not self.open_set:
            return
        if not self._class_to_idx:
            raise ConfigError(f"LabelEncoder '{self.name}' must be fitted before prepare_split().")
        require_columns(frame, (self.column,), context=f"LabelEncoder '{self.name}'")

        unseen = sorted(
            {
                str(raw)
                for raw in frame[self.column].tolist()
                if not is_missing(raw) and str(raw) not in self._class_to_idx and str(raw) not in self._eval_to_idx
            },
        )
        next_idx = len(self._class_to_idx) + len(self._eval_to_idx)
        for offset, label in enumerate(unseen):
            self._eval_to_idx[label] = next_idx + offset

    def load(self, row: Mapping[str, Any]) -> Any:
        """Read raw class cell (preserving missing values for `ignore_index`)."""
        if self.column not in row:
            raise ConfigError(f"LabelEncoder '{self.name}': column '{self.column}' not found in row.")
        return row[self.column]

    def encode(self, value: Any) -> torch.Tensor:
        """Encode class label into a scalar `int64` tensor, or `ignore_index` if missing."""
        if is_missing(value):
            return torch.tensor(self.ignore_index, dtype=torch.long)
        return torch.tensor(self.lookup_index(value), dtype=torch.long)

    def lookup_index(self, raw: Any) -> int:
        """Map one non-missing raw label into its fitted (or open-set eval) class index."""
        if not self._class_to_idx:
            raise ConfigError(f"LabelEncoder '{self.name}' must be fitted before encoding.")
        label = str(raw)
        idx = self._class_to_idx.get(label)
        if idx is None and self.open_set:
            idx = self._eval_to_idx.get(label)
        if idx is None:
            raise DataError(
                f"LabelEncoder '{self.name}': unknown class '{label}'; expected one of {list(self._classes)}.",
            )
        return idx

    def class_indices(self, frame: pd.DataFrame) -> list[int]:
        """Map every row in `frame` to its integer class index without allocating tensors."""
        if not self._class_to_idx:
            raise ConfigError(f"LabelEncoder '{self.name}' must be fitted before computing class indices.")
        require_columns(frame, (self.column,), context=f"LabelEncoder '{self.name}'")

        indices: list[int] = []
        for raw in frame[self.column].tolist():
            if is_missing(raw):
                raise DataError(f"LabelEncoder '{self.name}': missing label in column '{self.column}'.")
            indices.append(self.lookup_index(raw))
        return indices
