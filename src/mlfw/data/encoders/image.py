"""Image input encoder decoding image paths into uint8 pixel arrays."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

from mlfw.core import ConfigError, Geometry, InputEncoder, InputInfo, Modality
from mlfw.data.encoders.base import (
    input_registry,
    load_uint8_image,
    read_required_cell,
    resolve_path,
    validate_column,
)


@input_registry.register("image")
class ImageEncoder(InputEncoder):
    """Decodes image files into uint8 arrays and ensures contiguous output after transforms.

    Args:
        column (str): Table column containing relative or absolute image paths.
        root_dir (str | Path | None): Optional base directory prepended to relative paths.
        color_mode (Literal['RGB', 'L']): Target color mode. Defaults to ``'RGB'``.
    """

    def __init__(
        self,
        column: str,
        root_dir: str | Path | None = None,
        color_mode: Literal["RGB", "L"] = "RGB",
    ) -> None:
        if color_mode not in {"RGB", "L"}:
            raise ConfigError(f"ImageEncoder: unsupported color_mode '{color_mode}'; expected 'RGB' or 'L'.")
        self.column = validate_column(column, context="ImageEncoder")
        self.root_dir = Path(root_dir) if root_dir is not None else None
        self.color_mode = color_mode

    @property
    def geometry(self) -> Geometry:
        """Images undergo spatial transforms alongside any associated masks."""
        return Geometry.IMAGE

    def describe(self, name: str) -> InputInfo:
        """Describe this input stream as ``Modality.IMAGE``."""
        return InputInfo(name=name, modality=Modality.IMAGE)

    def load(self, row: Mapping[str, Any]) -> np.ndarray[Any, Any]:
        """Load raw pixels in ``self.color_mode`` before spatial transforms run."""
        raw_path = read_required_cell(row, self.column, context="ImageEncoder")
        path = resolve_path(raw_path, self.root_dir)
        return load_uint8_image(path, mode=self.color_mode, context="ImageEncoder")

    def encode(self, value: Any) -> Any:
        """Ensure post-transform NumPy arrays (including flipped views) are contiguous for collation."""
        if isinstance(value, torch.Tensor):
            return value
        if isinstance(value, np.ndarray):
            return np.ascontiguousarray(value)
        return value
