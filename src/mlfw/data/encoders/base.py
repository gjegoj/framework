"""Shared encoder validation, image decoding and tensor conversion."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch

from mlfw.core import ConfigError, DataError
from mlfw.data.columns import read_cell, require_column_values


def validate_ignore_index(ignore_index: int | None, *, context: str) -> int | None:
    """Ensure ``ignore_index`` is either ``None`` or a plain integer (not ``bool``)."""
    if ignore_index is not None and type(ignore_index) is not int:
        raise ConfigError(f"{context}: 'ignore_index' must be an int or None, got {ignore_index!r}.")
    return ignore_index


def require_path_column(frame: pd.DataFrame, column: str, *, context: str) -> None:
    """Reject missing or blank image and mask paths without opening files."""
    paths = require_column_values(frame, column, context=context)
    if any(isinstance(path, str) and not path.strip() for path in paths):
        raise DataError(f"{context}: blank path in column '{column}'.")


def _resolve_path(raw_path: Any, root_dir: Path | None) -> Path:
    candidate = Path(str(raw_path))
    return candidate if candidate.is_absolute() or root_dir is None else root_dir / candidate


type FileReader = Callable[[Path, int], np.ndarray[Any, Any] | None]


def load_image_cell(
    row: Mapping[str, Any],
    column: str,
    *,
    root_dir: Path | None,
    flags: int,
    context: str,
    reader: FileReader | None = None,
) -> np.ndarray[Any, Any]:
    """Read an image path cell from ``row`` and decode it via optional ``reader`` or ``cv2.imread(..., flags)``."""
    raw_path = read_cell(row, column, context=context)
    path = _resolve_path(raw_path, root_dir)
    if reader is not None:
        try:
            cached = reader(path, flags)
        except DataError as exc:
            message = str(exc)
            prefix = f"{context}: "
            raise DataError(message if message.startswith(prefix) else f"{prefix}{message}") from exc
        if cached is not None:
            return cached
    try:
        image = cv2.imread(str(path), flags)
    except cv2.error as exc:
        raise DataError(f"{context}: Could not decode image file: '{path}': {exc}") from exc
    if image is None:
        if not path.exists():
            raise DataError(f"{context}: file does not exist: '{path}'.")
        raise DataError(f"{context}: Could not decode image file: '{path}'.")
    return image


def single_threaded_cv2(worker_id: int) -> None:
    """Disable OpenCV's internal thread pool inside DataLoader workers to avoid thread contention."""
    del worker_id
    cv2.setNumThreads(0)


def to_contiguous_tensor(value: Any, *, dtype: torch.dtype | None = None) -> torch.Tensor:
    """Convert tensors or negative-stride NumPy views (from flip augmentations) to PyTorch tensors."""
    if isinstance(value, torch.Tensor):
        tensor = value
    elif isinstance(value, np.ndarray):
        tensor = torch.as_tensor(np.ascontiguousarray(value))
    else:
        tensor = torch.as_tensor(value)
    return tensor.to(dtype=dtype) if dtype is not None else tensor
