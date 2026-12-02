"""Unit tests for ImageEncoder."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from mlfw.core import ConfigError, DataError, Geometry, Modality
from mlfw.data.encoders import ImageEncoder, input_registry


def test_image_encoder_is_registered() -> None:
    assert input_registry.get("image") is ImageEncoder


@pytest.mark.parametrize(
    ("color_mode", "expected_shape"),
    [
        ("RGB", (8, 10, 3)),
        ("L", (8, 10)),
    ],
)
def test_image_encoder_loads_writable_uint8_array_in_expected_mode(
    tmp_path: Path,
    color_mode: str,
    expected_shape: tuple[int, ...],
) -> None:
    img_path = tmp_path / "imgs" / "sample.png"
    img_path.parent.mkdir(parents=True)
    Image.new("RGB", (10, 8), color=(20, 40, 60)).save(img_path)

    encoder = ImageEncoder(column="path", root_dir=tmp_path / "imgs", color_mode=color_mode)  # type: ignore[arg-type]
    assert encoder.geometry is Geometry.IMAGE
    assert encoder.describe("photo").modality is Modality.IMAGE

    arr = encoder.load({"path": "sample.png"})
    assert arr.dtype == np.uint8
    assert arr.shape == expected_shape
    assert arr.flags["W"]

    flipped_view = arr[:, ::-1]
    assert encoder.encode(flipped_view).flags.c_contiguous


@pytest.mark.parametrize(
    ("row", "expected_exc", "msg_fragment"),
    [
        ({}, ConfigError, "not found"),
        ({"path": None}, DataError, "missing value"),
        ({"path": "missing.png"}, DataError, "does not exist"),
    ],
)
def test_image_encoder_distinguishes_schema_and_data_errors(
    tmp_path: Path,
    row: dict[str, object],
    expected_exc: type[Exception],
    msg_fragment: str,
) -> None:
    encoder = ImageEncoder(column="path", root_dir=tmp_path)
    with pytest.raises(expected_exc, match=msg_fragment):
        encoder.load(row)


def test_image_encoder_rejects_unsupported_color_mode() -> None:
    with pytest.raises(ConfigError, match="color_mode"):
        ImageEncoder(column="path", color_mode="RGBA")  # type: ignore[arg-type]
