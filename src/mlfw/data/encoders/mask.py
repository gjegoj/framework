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
    resolve_path,
    target_registry,
    to_contiguous_tensor,
    validate_column,
)


@target_registry.register("mask")
class MaskEncoder(TargetEncoder):
    """Encodes semantic or binary segmentation masks as ``torch.long`` spatial index planes.

    Args:
        name (str): Task name injected by the registry.
        column (str): Table column containing mask file paths.
        num_classes (int | None): Number of semantic classes (>= 2) when declared explicitly.
        root_dir (str | Path | None): Optional base directory prepended to relative mask paths.
        ignore_index (int | None): Optional pixel index ignored by the segmentation loss.
        image_input (str | None): Explicit image input name this mask aligns with in multi-image runs.
    """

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
        context = f"MaskEncoder '{name}'"
        self.name = name
        self.column = validate_column(column, context=context)
        if num_classes is not None and (
            isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes < 2
        ):
            raise ConfigError(f"{context}: 'num_classes' must be an int >= 2, got {num_classes!r}.")
        if ignore_index is not None and (isinstance(ignore_index, bool) or not isinstance(ignore_index, int)):
            raise ConfigError(f"{context}: 'ignore_index' must be an int or None, got {ignore_index!r}.")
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
        """Verify mask column exists and emit ``Geometry.MASK`` ``TargetInfo``."""
        require_columns(train_frame, (self.column,), context=f"MaskEncoder '{self.name}'")
        return TargetInfo(
            name=self.name,
            num_classes=self.num_classes,
            ignore_index=self.ignore_index,
            geometry=Geometry.MASK,
        )

    def validate(self, frame: pd.DataFrame) -> None:
        """Verify mask column exists on evaluation splits without decoding every file upfront."""
        require_columns(frame, (self.column,), context=f"MaskEncoder '{self.name}'")

    def load(self, row: Mapping[str, Any]) -> np.ndarray[Any, Any]:
        """Decode grayscale mask into a uint8 ``(H, W)`` array before spatial transforms run."""
        context = f"MaskEncoder '{self.name}'"
        raw_path = read_required_cell(row, self.column, context=context)
        path = resolve_path(raw_path, self.root_dir)
        return load_uint8_image(path, mode="L", context=context)

    def encode(self, value: Any) -> torch.Tensor:
        """Convert post-transform mask into an ``int64`` class-index tensor."""
        return to_contiguous_tensor(value, dtype=torch.long)
