"""Image input encoder decoding image paths into uint8 pixel arrays."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import pandas as pd
import torch

from mlfw.core import ConfigError, Geometry, InputEncoder, InputInfo, Modality
from mlfw.data.columns import validate_column
from mlfw.data.encoders.base import FileReader, load_image_cell, require_path_column
from mlfw.data.registry import input_registry

_COLOR_MODE_FLAGS: dict[str, int] = {
    "RGB": cv2.IMREAD_COLOR_RGB,
    "GRAY": cv2.IMREAD_GRAYSCALE,
}


@input_registry.register("image")
class ImageEncoder(InputEncoder):
    """Decodes image files into uint8 arrays and ensures contiguous output after transforms.

    Images follow EXIF orientation. Masks use stored pixels. Align both in the
    same orientation when preparing paired files.

    Args:
        column (str): Table column containing relative or absolute image paths.
        root_dir (str | Path | None): Optional base directory prepended to relative paths.
        color_mode (Literal['RGB', 'GRAY']): Target color mode. Defaults to ``'RGB'``.
    """

    def __init__(
        self,
        column: str,
        root_dir: str | Path | None = None,
        color_mode: Literal["RGB", "GRAY"] = "RGB",
    ) -> None:
        self._context = "ImageEncoder"
        flags = _COLOR_MODE_FLAGS.get(color_mode)
        if flags is None:
            raise ConfigError(f"{self._context}: unsupported color_mode '{color_mode}'; expected 'RGB' or 'GRAY'.")
        self.column = validate_column(column, context=self._context)
        self.root_dir = Path(root_dir) if root_dir is not None else None
        self.color_mode = color_mode
        self._flags = flags
        self._file_reader: FileReader | None = None

    @property
    def geometry(self) -> Geometry:
        """Images undergo spatial transforms alongside any associated masks."""
        return Geometry.IMAGE

    def describe(self, name: str) -> InputInfo:
        """Describe this input stream as ``Modality.IMAGE``."""
        return InputInfo(name=name, modality=Modality.IMAGE)

    def validate(self, frame: pd.DataFrame) -> None:
        require_path_column(frame, self.column, context=self._context)

    def load(self, row: Mapping[str, Any]) -> np.ndarray[Any, Any]:
        """Load raw pixels in ``self.color_mode`` before spatial transforms run."""
        return load_image_cell(
            row,
            self.column,
            root_dir=self.root_dir,
            flags=self._flags,
            context=self._context,
            reader=self._file_reader,
        )

    def encode(self, value: Any) -> Any:
        """Ensure post-transform NumPy arrays (including flipped views) are contiguous for collation."""
        if isinstance(value, torch.Tensor):
            return value
        if isinstance(value, np.ndarray):
            return np.ascontiguousarray(value)
        return value
