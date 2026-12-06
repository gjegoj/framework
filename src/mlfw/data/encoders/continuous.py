"""Continuous scalar and multi-output regression target encoder."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd
import torch

from mlfw.core import TargetInfo
from mlfw.data.encoders.base import (
    TargetEncoder,
    parse_finite_float,
    read_cell,
    require_columns,
    target_registry,
    validate_column,
    validate_columns,
)


@target_registry.register("continuous")
class ContinuousEncoder(TargetEncoder):
    """Encodes single-column scalar or multi-column continuous targets as finite ``float32`` tensors.

    Args:
        name (str): Task name injected by the registry.
        column (str | Sequence[str]): Single target column (scalar output) or sequence of columns (1D vector output).
    """

    def __init__(self, name: str, column: str | Sequence[str]) -> None:
        self.name = name
        self._context = f"ContinuousEncoder '{name}'"
        if isinstance(column, str):
            self._columns: tuple[str, ...] = (validate_column(column, context=self._context),)
            self._scalar = True
        else:
            self._columns = validate_columns(column, context=self._context)
            self._scalar = False

    def fit(self, train_frame: pd.DataFrame) -> TargetInfo:
        """Validate continuous target column(s) in ``train_frame`` and emit ``TargetInfo``."""
        self.validate(train_frame)
        return TargetInfo(
            name=self.name,
            num_outputs=len(self._columns),
        )

    def validate(self, frame: pd.DataFrame) -> None:
        """Verify every cell in the target column(s) is a finite ``float32``-representable numeric value."""
        require_columns(frame, self._columns, context=self._context)
        for col in self._columns:
            for raw in frame[col].tolist():
                parse_finite_float(raw, col, context=self._context, check_float32=True)

    def load(self, row: Mapping[str, Any]) -> float | list[float]:
        """Parse and validate finite numeric target value(s) from ``row``."""
        values = [
            parse_finite_float(
                read_cell(row, col, context=self._context), col, context=self._context, check_float32=True
            )
            for col in self._columns
        ]
        return values[0] if self._scalar else values

    def encode(self, value: Any) -> torch.Tensor:
        """Convert validated float(s) into a scalar or 1D ``float32`` tensor."""
        return torch.tensor(value, dtype=torch.float32)
