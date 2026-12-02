"""Segmentation mask target encoder decoding grayscale planes into long index tensors."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from mlfw.core import ConfigError, Geometry, TargetInfo
from mlfw.data.encoders.base import (
    TargetEncoder,
    load_uint8_image,
    read_required_cell,
    require_columns,
    resolve_file,
    target_registry,
    to_contiguous_tensor,
)


@target_registry.register("mask")
class MaskEncoder(TargetEncoder):
    """Encodes semantic or binary segmentation masks as `torch.long` spatial index planes."""

    def __init__(
        self,
        name: str,
        column: str,
        *,
        num_classes: int | None = None,
        root_dir: str | Path | None = None,
        ignore_index: int | None = None,
        image_input: str | None = None,
    ) -> None:
        if num_classes is not None and num_classes < 2:
            raise ConfigError(f"MaskEncoder '{name}': 'num_classes' must be >= 2 when specified, got {num_classes}.")
        self.name = name
        self.column = column
        self.num_classes = num_classes
        self.root_dir = Path(root_dir) if root_dir is not None else None
        self.ignore_index = ignore_index
        self._image_input = image_input

    @property
    def geometry(self) -> Geometry:
        """Masks move jointly with their aligned image input under spatial transforms."""
        return Geometry.MASK

    @property
    def image_input(self) -> str | None:
        return self._image_input

    def fit(self, train_frame: pd.DataFrame) -> TargetInfo:
        """Verify mask column exists and emit `Geometry.MASK` TargetInfo."""
        require_columns(train_frame, (self.column,), context=f"MaskEncoder '{self.name}'")
        return TargetInfo(
            name=self.name,
            num_classes=self.num_classes,
            ignore_index=self.ignore_index,
            geometry=Geometry.MASK,
        )

    def load(self, row: Mapping[str, Any]) -> np.ndarray[Any, Any]:
        """Decode grayscale mask into a writable uint8 `(H, W)` array before transforms run."""
        raw_path = read_required_cell(row, self.column, context=f"MaskEncoder '{self.name}'")
        path = resolve_file(raw_path, self.root_dir, context=f"MaskEncoder '{self.name}'")
        return load_uint8_image(path, mode="L")

    def encode(self, value: Any) -> torch.Tensor:
        """Convert post-transform mask into an `int64` class-index tensor."""
        return to_contiguous_tensor(value, dtype=torch.long)
