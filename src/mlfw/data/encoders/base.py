"""Shared contracts, validation, file loading, and tensor helpers for data encoders."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
import pandas as pd
import torch
from PIL import Image

from mlfw.core import CATALOG, ConfigError, DataError, Geometry, InputEncoder, Registry, TargetInfo


def is_missing(value: Any) -> bool:
    """Return True when a table cell represents NA/null without choking on containers."""
    if value is None:
        return True
    if isinstance(value, (list, tuple, dict, set, np.ndarray)):
        return False
    return bool(pd.isna(value))


def require_columns(frame: pd.DataFrame, columns: Sequence[str], *, context: str) -> None:
    """Verify every expected column exists on `frame` or raise `ConfigError`."""
    missing = [col for col in columns if col not in frame.columns]
    if missing:
        raise ConfigError(f"{context}: column(s) {missing} not found in table columns {list(frame.columns)}.")


def read_required_cell(row: Mapping[str, Any], column: str, *, context: str) -> Any:
    """Read a non-missing cell from `row[column]`, distinguishing schema vs row errors."""
    if column not in row:
        raise ConfigError(f"{context}: column '{column}' not found in dataset row.")
    value = row[column]
    if is_missing(value):
        raise DataError(f"{context}: missing value in column '{column}'.")
    return value


def resolve_file(raw_path: Any, root_dir: Path | None, *, context: str) -> Path:
    """Resolve a relative or absolute path against `root_dir` and confirm it exists on disk."""
    candidate = Path(str(raw_path))
    resolved = candidate if candidate.is_absolute() or root_dir is None else root_dir / candidate
    if not resolved.exists():
        raise DataError(f"{context}: file does not exist: '{resolved}'.")
    return resolved


def load_uint8_image(path: Path, *, mode: str) -> np.ndarray[Any, Any]:
    """Decode an image file into a writable uint8 NumPy array compatible with OpenCV/PyTorch."""
    with Image.open(path) as img:
        return np.array(img.convert(mode), dtype=np.uint8, copy=True)


def to_contiguous_tensor(value: Any, *, dtype: torch.dtype | None = None) -> torch.Tensor:
    """Convert tensors or negative-stride NumPy views (from flip augmentations) to PyTorch tensors."""
    if isinstance(value, torch.Tensor):
        tensor = value
    elif isinstance(value, np.ndarray):
        tensor = torch.as_tensor(np.ascontiguousarray(value))
    else:
        tensor = torch.as_tensor(value)
    return tensor.to(dtype=dtype) if dtype is not None else tensor


@runtime_checkable
class ClassIndexedTarget(Protocol):
    """Target encoder capable of mapping training rows directly to class indices for sampling."""

    def class_indices(self, frame: pd.DataFrame) -> list[int]: ...


class TargetEncoder(ABC):
    """Encodes one task target across fit (train-only) -> load (pre-transform) -> encode (tensor)."""

    @property
    def geometry(self) -> Geometry:
        """How raw values participate in spatial transforms before encoding."""
        return Geometry.NONE

    @property
    def image_input(self) -> str | None:
        """Optional explicit image input name when the dataset defines multiple image streams."""
        return None

    def prepare_split(self, frame: pd.DataFrame) -> None:
        """Optional hook run on non-train splits after `fit(train)` before DataLoader workers spawn."""
        del frame

    @abstractmethod
    def fit(self, train_frame: pd.DataFrame) -> TargetInfo:
        """Infer metadata and encoding tables strictly from `train_frame`."""

    @abstractmethod
    def load(self, row: Mapping[str, Any]) -> Any:
        """Extract or decode the raw target value from `row` before sample transforms run."""

    @abstractmethod
    def encode(self, value: Any) -> torch.Tensor:
        """Finalize the post-transform target value into a training tensor."""


input_registry: Registry[InputEncoder] = CATALOG.registry("inputs")
target_registry: Registry[TargetEncoder] = CATALOG.registry("targets")
