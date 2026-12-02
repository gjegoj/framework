"""Continuous scalar and multi-output regression target encoder."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
import torch

from mlfw.core import ConfigError, DataError, TargetInfo
from mlfw.data.encoders.base import TargetEncoder, read_required_cell, require_columns, target_registry


@target_registry.register("continuous")
class ContinuousEncoder(TargetEncoder):
    """Encodes single-column scalar or multi-column continuous targets as finite `float32` tensors."""

    def __init__(self, name: str, column: str | Sequence[str]) -> None:
        self.name = name
        if isinstance(column, str):
            self._columns: tuple[str, ...] = (column,)
            self._scalar = True
        else:
            cols = tuple(column)
            if not cols:
                raise ConfigError(f"ContinuousEncoder '{name}': column sequence cannot be empty.")
            self._columns = cols
            self._scalar = False

    def fit(self, train_frame: pd.DataFrame) -> TargetInfo:
        """Verify continuous target column(s) exist in `train_frame`."""
        require_columns(train_frame, self._columns, context=f"ContinuousEncoder '{self.name}'")
        return TargetInfo(
            name=self.name,
            num_outputs=len(self._columns),
        )

    def load(self, row: Mapping[str, Any]) -> float | list[float]:
        """Parse and validate finite numeric target value(s) from `row`."""
        values: list[float] = []
        for col in self._columns:
            raw = read_required_cell(row, col, context=f"ContinuousEncoder '{self.name}'")
            try:
                num = float(raw)
            except (TypeError, ValueError) as exc:
                raise DataError(
                    f"ContinuousEncoder '{self.name}': non-numeric value '{raw}' in column '{col}'.",
                ) from exc
            if not np.isfinite(num):
                raise DataError(f"ContinuousEncoder '{self.name}': non-finite value '{raw}' in column '{col}'.")
            values.append(num)
        return values[0] if self._scalar else values

    def encode(self, value: Any) -> torch.Tensor:
        """Convert validated float(s) into a scalar or 1D `float32` tensor."""
        return torch.tensor(value, dtype=torch.float32)
