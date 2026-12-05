"""Unit tests for MaskEncoder."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from mlfw.core import ConfigError, Geometry, Modality
from mlfw.data.encoders import MaskEncoder, MaskInputEncoder, input_registry


@pytest.mark.parametrize(
    ("num_classes", "raw_pixels"),
    [
        (None, [[0, 1], [1, 0]]),
        (3, [[0, 1], [2, 0]]),
    ],
)
def test_mask_encoder_loads_uint8_and_encodes_negative_stride_view_to_long(
    tmp_path: Path,
    num_classes: int | None,
    raw_pixels: list[list[int]],
) -> None:
    Image.fromarray(np.array(raw_pixels, dtype=np.uint8), mode="L").save(tmp_path / "mask.png")

    encoder = MaskEncoder(name="seg", column="mask", num_classes=num_classes, root_dir=tmp_path)
    info = encoder.fit(pd.DataFrame({"mask": ["mask.png"]}))

    assert encoder.geometry is Geometry.MASK
    assert info.geometry is Geometry.MASK
    assert info.num_classes == num_classes

    raw = encoder.load({"mask": "mask.png"})
    assert raw.dtype == np.uint8

    flipped_view = raw[:, ::-1]
    tensor = encoder.encode(flipped_view)
    assert tensor.dtype == torch.long
    assert tensor.tolist() == [list(reversed(row)) for row in raw_pixels]


def test_mask_encoder_requires_at_least_two_classes_when_specified() -> None:
    with pytest.raises(ConfigError, match="num_classes"):
        MaskEncoder(name="seg", column="mask", num_classes=1)


def test_mask_input_encoder_loads_and_encodes_negative_stride_view(tmp_path: Path) -> None:
    assert input_registry.get("mask") is MaskInputEncoder
    pixels = [[0, 1], [1, 0]]
    Image.fromarray(np.array(pixels, dtype=np.uint8), mode="L").save(tmp_path / "roi.png")

    encoder = MaskInputEncoder(column="roi", root_dir=tmp_path, image_input="left")
    assert encoder.geometry is Geometry.MASK
    assert encoder.image_input == "left"
    assert encoder.describe("roi").modality is Modality.IMAGE

    raw = encoder.load({"roi": "roi.png"})
    assert raw.dtype == np.uint8
    tensor = encoder.encode(raw[:, ::-1])
    assert tensor.dtype == torch.long
    assert tensor.tolist() == [list(reversed(row)) for row in pixels]

    with pytest.raises(ConfigError, match="not found"):
        encoder.load({})
