"""Continuous scalar and multi-output regression target encoder."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
import torch

from mlfw.core import ConfigError, DataError, TargetEncoder, TargetInfo, normalize_value_range
from mlfw.data.columns import parse_finite_float, read_cell, require_columns, validate_column, validate_columns
from mlfw.data.registry import target_registry


@target_registry.register("continuous")
class ContinuousEncoder(TargetEncoder):
    """Encodes single-column scalar or multi-column continuous targets as finite ``float32`` tensors.

    Args:
        name (str): Task key supplied by the experiment builder.
        column (str | Sequence[str] | None): Single target column, sequence of columns, or ``None`` for schema-only
            carry-over heads.
        value_range (Sequence[float] | None): Optional inclusive ``[low, high]`` bounds enforced on ``validate``
            and ``encode`` (after sample transforms).
        num_outputs (int | None): Component count when ``column`` is ``None`` (defaults to ``1``); must match
            the column count if also supplied with columns.
    """

    def __init__(
        self,
        name: str,
        column: str | Sequence[str] | None,
        value_range: Sequence[float] | None = None,
        *,
        num_outputs: int | None = None,
    ) -> None:
        self.name = name
        self._context = f"ContinuousEncoder '{name}'"
        if num_outputs is not None and (type(num_outputs) is not int or num_outputs < 1):
            raise ConfigError(f"{self._context}: 'num_outputs' must be a positive integer, got {num_outputs!r}.")
        if column is None:
            resolved_outputs = 1 if num_outputs is None else num_outputs
            self._columns: tuple[str, ...] = ()
            self._num_outputs = resolved_outputs
            self._scalar = resolved_outputs == 1
        elif isinstance(column, str):
            self._columns = (validate_column(column, context=self._context),)
            self._num_outputs = 1
            self._scalar = True
        else:
            self._columns = validate_columns(column, context=self._context)
            self._num_outputs = len(self._columns)
            self._scalar = False

        if column is not None and num_outputs is not None and num_outputs != self._num_outputs:
            raise ConfigError(
                f"{self._context}: 'num_outputs' ({num_outputs!r}) does not match "
                f"{self._num_outputs} declared column(s).",
            )

        self.value_range = None if value_range is None else normalize_value_range(value_range, context=self._context)
        if self.value_range is not None:
            bounds = torch.tensor(self.value_range, dtype=torch.float32)
            if not bool(torch.isfinite(bounds).all() and bounds[0] < bounds[1]):
                low, high = self.value_range
                raise ConfigError(
                    f"{self._context}: 'value_range' bounds must be finite and distinct in float32, "
                    f"got [{low}, {high}].",
                )

    @property
    def has_column(self) -> bool:
        return bool(self._columns)

    @property
    def columns(self) -> tuple[str, ...]:
        """Ordered target column names read by this encoder (empty when ``column`` is ``None``)."""
        return self._columns

    def describe(self) -> TargetInfo:
        """Return ``TargetInfo`` for the declared continuous output shape and range."""
        return TargetInfo(
            name=self.name,
            num_outputs=self._num_outputs,
            value_range=self.value_range,
            has_target=self.has_column,
        )

    def fit(self, train_frame: pd.DataFrame) -> TargetInfo:
        """Validate continuous target column(s) in ``train_frame`` and emit ``TargetInfo``."""
        if not self._columns:
            raise ConfigError(f"{self._context}: column is None; cannot read table data.")
        self.validate(train_frame)
        return self.describe()

    def _parse_cell(self, raw: Any, column: str) -> float:
        return parse_finite_float(raw, column, context=self._context, check_float32=True)

    def _is_in_range(self, number: float) -> bool:
        if self.value_range is None:
            return True
        low, high = self.value_range
        return bool(np.float32(low) <= np.float32(number) <= np.float32(high))

    def validate(self, frame: pd.DataFrame) -> None:
        """Verify every cell in the target column(s) is a finite ``float32`` number within ``value_range``."""
        if not self._columns:
            raise ConfigError(f"{self._context}: column is None; cannot read table data.")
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
        if not self._columns:
            raise ConfigError(f"{self._context}: column is None; cannot read table data.")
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
        if not self._columns:
            raise ConfigError(f"{self._context}: column is None; cannot read table data.")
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
