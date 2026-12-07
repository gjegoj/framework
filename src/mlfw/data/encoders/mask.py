"""Grayscale mask encoders for auxiliary ROI masks and segmentation targets."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch

from mlfw.core import DataError, Geometry, InputEncoder, InputInfo, Modality, TargetInfo
from mlfw.data.encoders.base import (
    TargetEncoder,
    input_registry,
    load_image_cell,
    require_columns,
    target_registry,
    to_contiguous_tensor,
    validate_column,
    validate_ignore_index,
)
from mlfw.data.encoders.vocabulary import ClassVocabulary, resolve_classes


@input_registry.register("mask")
class MaskInputEncoder(InputEncoder):
    """Decodes grayscale mask files for transform-only auxiliary ROI masks in ``data.aux``.

    Args:
        column (str): Table column containing mask file paths.
        root_dir (str | Path | None): Optional base directory prepended to relative mask paths.
        image_input (str | None): Explicit image input name this mask aligns with in multi-image runs.
    """

    def __init__(
        self,
        column: str,
        root_dir: str | Path | None = None,
        *,
        image_input: str | None = None,
    ) -> None:
        self._context = "MaskInputEncoder"
        self.column = validate_column(column, context=self._context)
        self.root_dir = Path(root_dir) if root_dir is not None else None
        self._image_input = image_input

    @property
    def geometry(self) -> Geometry:
        """Auxiliary/input masks undergo spatial transforms without photometric changes."""
        return Geometry.MASK

    @property
    def image_input(self) -> str | None:
        return self._image_input

    def describe(self, name: str) -> InputInfo:
        """Describe this input stream as ``Modality.IMAGE``."""
        return InputInfo(name=name, modality=Modality.IMAGE)

    def load(self, row: Mapping[str, Any]) -> np.ndarray[Any, Any]:
        """Decode single-channel integer mask into a 2D array before spatial transforms run."""
        mask = load_image_cell(
            row, self.column, root_dir=self.root_dir, flags=cv2.IMREAD_UNCHANGED, context=self._context
        )
        if mask.ndim != 2 or not np.issubdtype(mask.dtype, np.integer):
            raise DataError(
                f"{self._context}: mask must be a single-channel integer image (8-bit or 16-bit grayscale), "
                f"got shape {mask.shape} and dtype {mask.dtype} (paletted or RGB/RGBA masks are not supported).",
            )
        return mask

    def encode(self, value: Any) -> torch.Tensor:
        """Convert post-transform mask into an ``int64`` tensor."""
        return to_contiguous_tensor(value, dtype=torch.long)


@target_registry.register("mask")
class MaskEncoder(TargetEncoder):
    """Encodes semantic or binary segmentation masks as ``torch.long`` spatial index planes.

    Args:
        name (str): Task name injected by the registry.
        column (str): Table column containing mask file paths.
        classes (ClassVocabulary): Ordered class names, contiguous ``0..N-1`` index mapping, or path to a ``.txt`` file
            with one class name per line (>= 2 classes).
        root_dir (str | Path | None): Optional base directory prepended to relative mask paths.
        ignore_index (int | None): Optional pixel index ignored by the segmentation loss.
        image_input (str | None): Explicit image input name this mask aligns with in multi-image runs.
    """

    def __init__(
        self,
        name: str,
        column: str,
        *,
        classes: ClassVocabulary,
        root_dir: str | Path | None = None,
        ignore_index: int | None = None,
        image_input: str | None = None,
    ) -> None:
        self.name = name
        self._context = f"MaskEncoder '{name}'"
        self.column = validate_column(column, context=self._context)
        self.classes = resolve_classes(classes, context=self._context, min_classes=2)
        self.ignore_index = validate_ignore_index(ignore_index, context=self._context)
        self.root_dir = Path(root_dir) if root_dir is not None else None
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
        require_columns(train_frame, (self.column,), context=self._context)
        return TargetInfo(
            name=self.name,
            classes=self.classes,
            ignore_index=self.ignore_index,
            geometry=Geometry.MASK,
        )

    def validate(self, frame: pd.DataFrame) -> None:
        """Verify mask column exists on evaluation splits without decoding every file upfront."""
        require_columns(frame, (self.column,), context=self._context)

    def load(self, row: Mapping[str, Any]) -> np.ndarray[Any, Any]:
        """Decode single-channel integer mask into a 2D array before spatial transforms run."""
        mask = load_image_cell(
            row, self.column, root_dir=self.root_dir, flags=cv2.IMREAD_UNCHANGED, context=self._context
        )
        if mask.ndim != 2 or not np.issubdtype(mask.dtype, np.integer):
            raise DataError(
                f"{self._context}: mask must be a single-channel integer image (8-bit or 16-bit grayscale), "
                f"got shape {mask.shape} and dtype {mask.dtype} (paletted or RGB/RGBA masks are not supported).",
            )
        return mask

    def encode(self, value: Any) -> torch.Tensor:
        """Convert post-transform mask into an ``int64`` class-index tensor and verify index bounds."""
        raw = to_contiguous_tensor(value)
        if raw.is_floating_point():
            raise DataError(
                f"{self._context}: expected an integer mask after transforms, got floating-point dtype {raw.dtype}.",
            )
        tensor = raw.to(dtype=torch.long)
        if tensor.numel() > 0:
            num_classes = len(self.classes)
            out_of_range = (tensor < 0) | (tensor >= num_classes)
            if self.ignore_index is not None:
                out_of_range &= tensor != self.ignore_index
            if bool(out_of_range.any()):
                bad = int(tensor[out_of_range][0].item())
                ignore_note = f" (or ignore_index={self.ignore_index})" if self.ignore_index is not None else ""
                raise DataError(
                    f"{self._context}: mask contains out-of-range class index {bad}; "
                    f"expected 0..{num_classes - 1}{ignore_note}.",
                )
        return tensor
