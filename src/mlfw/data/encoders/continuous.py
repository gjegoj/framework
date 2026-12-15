"""Continuous scalar and multi-output regression target encoder."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
import torch

from mlfw.core import ConfigError, DataError, TargetInfo, normalize_value_range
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
        name (str): Task key supplied by the experiment builder.
        column (str | Sequence[str]): Single target column (scalar output) or sequence of columns (1D vector output).
        value_range (Sequence[float] | None): Optional inclusive ``[low, high]`` bounds enforced on ``validate``
            and ``encode`` (after sample transforms).
    """

    def __init__(
        self,
        name: str,
        column: str | Sequence[str],
        value_range: Sequence[float] | None = None,
    ) -> None:
        self.name = name
        self._context = f"ContinuousEncoder '{name}'"
        if isinstance(column, str):
            self._columns: tuple[str, ...] = (validate_column(column, context=self._context),)
            self._scalar = True
        else:
            self._columns = validate_columns(column, context=self._context, unique=True)
            self._scalar = False

        self.value_range = None if value_range is None else normalize_value_range(value_range, context=self._context)
        if self.value_range is not None:
            bounds = torch.tensor(self.value_range, dtype=torch.float32)
            if not bool(torch.isfinite(bounds).all() and bounds[0] < bounds[1]):
                low, high = self.value_range
                raise ConfigError(
                    f"{self._context}: 'value_range' bounds must be finite and distinct in float32, "
                    f"got [{low}, {high}].",
                )

    def fit(self, train_frame: pd.DataFrame) -> TargetInfo:
        """Validate continuous target column(s) in ``train_frame`` and emit ``TargetInfo``."""
        self.validate(train_frame)
        return TargetInfo(
            name=self.name,
            num_outputs=len(self._columns),
            value_range=self.value_range,
        )

    def _parse_cell(self, raw: Any, column: str) -> float:
        return parse_finite_float(raw, column, context=self._context, check_float32=True)

    def _is_in_range(self, number: float) -> bool:
        if self.value_range is None:
            return True
        low, high = self.value_range
        return bool(np.float32(low) <= np.float32(number) <= np.float32(high))

    def validate(self, frame: pd.DataFrame) -> None:
        """Verify every cell in the target column(s) is a finite ``float32`` number within ``value_range``."""
        require_columns(frame, self._columns, context=self._context)
        for column in self._columns:
            out_of_range = [
                number
                for raw in frame[column].tolist()
                if not self._is_in_range(number := self._parse_cell(raw, column))
            ]
            if out_of_range and self.value_range is not None:
                low, high = self.value_range
                preview = ", ".join(f"{item:g}" for item in out_of_range[:5])
                suffix = ", ..." if len(out_of_range) > 5 else ""
                raise DataError(
                    f"{self._context}: {len(out_of_range)} value(s) in column '{column}' lie outside "
                    f"value_range [{low}, {high}]: {preview}{suffix}.",
                )

    def load(self, row: Mapping[str, Any]) -> float | list[float]:
        """Parse and validate finite numeric target value(s) from ``row``."""
        values = [self._parse_cell(read_cell(row, column, context=self._context), column) for column in self._columns]
        return values[0] if self._scalar else values

    def _unpack_values(self, value: Any) -> list[Any]:
        expected = () if self._scalar else (len(self._columns),)
        if isinstance(value, (np.ndarray, torch.Tensor)):
            if tuple(value.shape) != expected or value.dtype in (torch.bool, np.dtype(bool)):
                raise DataError(
                    f"{self._context}: expected numeric target of shape {expected}, "
                    f"got shape {tuple(value.shape)} ({value.dtype}).",
                )
            return [value.item()] if self._scalar else value.tolist()
        if self._scalar:
            return [value]
        if (
            isinstance(value, (str, bytes, bytearray))
            or not isinstance(value, Sequence)
            or len(value) != len(self._columns)
        ):
            raise DataError(
                f"{self._context}: expected {len(self._columns)} values for columns {list(self._columns)}, "
                f"got {value!r}.",
            )
        return list(value)

    def encode(self, value: Any) -> torch.Tensor:
        """Convert validated float(s) into a scalar or 1D ``float32`` tensor."""
        checked: list[float] = []
        for raw, column in zip(self._unpack_values(value), self._columns, strict=True):
            number = self._parse_cell(raw, column)
            if not self._is_in_range(number) and self.value_range is not None:
                low, high = self.value_range
                raise DataError(
                    f"{self._context}: value {number:g} in column '{column}' lies outside value_range [{low}, {high}].",
                )
            checked.append(number)
        return torch.tensor(checked[0] if self._scalar else checked, dtype=torch.float32)
