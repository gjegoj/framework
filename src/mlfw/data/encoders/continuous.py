"""Continuous scalar and multi-output regression target encoder."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
import torch

from mlfw.core import ConfigError, DataError, TargetInfo
from mlfw.data.encoders.base import (
    TargetEncoder,
    is_missing,
    read_required_cell,
    require_columns,
    target_registry,
    validate_column,
)


@target_registry.register("continuous")
class ContinuousEncoder(TargetEncoder):
    """Encodes single-column scalar or multi-column continuous targets as finite ``float32`` tensors.

    Args:
        name (str): Task name injected by the registry.
        column (str | Sequence[str]): Single target column (scalar output) or sequence of columns
            (1D vector output).
    """

    def __init__(self, name: str, column: str | Sequence[str]) -> None:
        context = f"ContinuousEncoder '{name}'"
        self.name = name
        if isinstance(column, str):
            self._columns: tuple[str, ...] = (validate_column(column, context=context),)
            self._scalar = True
        else:
            cols = tuple(validate_column(col, context=context) for col in column)
            if not cols:
                raise ConfigError(f"{context}: column sequence cannot be empty.")
            self._columns = cols
            self._scalar = False

    def fit(self, train_frame: pd.DataFrame) -> TargetInfo:
        """Validate continuous target column(s) in ``train_frame`` and emit ``TargetInfo``."""
        self.validate(train_frame)
        return TargetInfo(
            name=self.name,
            num_outputs=len(self._columns),
        )

    def validate(self, frame: pd.DataFrame) -> None:
        """Verify every cell in the target column(s) is a finite numeric value."""
        require_columns(frame, self._columns, context=f"ContinuousEncoder '{self.name}'")
        for col in self._columns:
            for raw in frame[col].tolist():
                self._parse_float(raw, col)

    def load(self, row: Mapping[str, Any]) -> float | list[float]:
        """Parse and validate finite numeric target value(s) from ``row``."""
        values = [
            self._parse_float(read_required_cell(row, col, context=f"ContinuousEncoder '{self.name}'"), col)
            for col in self._columns
        ]
        return values[0] if self._scalar else values

    def encode(self, value: Any) -> torch.Tensor:
        """Convert validated float(s) into a scalar or 1D ``float32`` tensor."""
        return torch.tensor(value, dtype=torch.float32)

    def _parse_float(self, raw: Any, col: str) -> float:
        context = f"ContinuousEncoder '{self.name}'"
        if is_missing(raw):
            raise DataError(f"{context}: missing value in column '{col}'.")
        if isinstance(raw, bool):
            raise DataError(f"{context}: boolean value '{raw}' in numeric column '{col}'.")
        try:
            num = float(raw)
        except (TypeError, ValueError) as exc:
            raise DataError(f"{context}: non-numeric value '{raw}' in column '{col}'.") from exc
        if not np.isfinite(num):
            raise DataError(f"{context}: non-finite value '{raw}' in column '{col}'.")
        return num
