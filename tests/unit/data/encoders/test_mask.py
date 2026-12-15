"""Unit tests for MaskEncoder and MaskInputEncoder."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from mlfw.core import ConfigError, DataError, Geometry, Modality
from mlfw.data.encoders import MaskEncoder, MaskInputEncoder, input_registry


@pytest.mark.parametrize(
    ("classes", "raw_pixels"),
    [
        (["bg", "fg"], [[0, 1], [1, 0]]),
        ({0: "background", 1: "cat", 2: "dog"}, [[0, 1], [2, 0]]),
    ],
)
def test_mask_encoder_loads_uint8_and_encodes_negative_stride_view_to_long(
    tmp_path: Path,
    classes: list[str] | dict[int, str],
    raw_pixels: list[list[int]],
) -> None:
    Image.fromarray(np.array(raw_pixels, dtype=np.uint8), mode="L").save(tmp_path / "mask.png")

    encoder = MaskEncoder(name="seg", column="mask", classes=classes, root_dir=tmp_path)
    info = encoder.fit(pd.DataFrame({"mask": ["mask.png"]}))

    assert info.geometry is Geometry.MASK
    assert info.num_classes == len(classes)
    assert info.classes == encoder.classes

    raw = encoder.load({"mask": "mask.png"})
    assert raw.dtype == np.uint8

    flipped_view = raw[:, ::-1]
    tensor = encoder.encode(flipped_view)
    assert tensor.dtype == torch.long
    assert tensor.tolist() == [list(reversed(row)) for row in raw_pixels]


def test_mask_encoder_resolves_classes_from_file_and_requires_at_least_two(tmp_path: Path) -> None:
    vocab_file = tmp_path / "classes.txt"
    vocab_file.write_text("bg\n\nfg\n", encoding="utf-8")

    encoder = MaskEncoder(name="seg", column="mask", classes=vocab_file, ignore_index=255)
    info = encoder.fit(pd.DataFrame({"mask": ["m.png"]}))
    assert info.classes == ("bg", "fg")
    assert info.num_classes == 2
    assert info.ignore_index == 255

    with pytest.raises(ConfigError, match="at least 2"):
        MaskEncoder(name="seg", column="mask", classes=["background"])
    with pytest.raises(ConfigError, match="ignore_index"):
        MaskEncoder(name="seg", column="mask", classes=["bg", "fg"], ignore_index=True)


def test_target_mask_paths_are_required_before_decoding() -> None:
    encoder = MaskEncoder("region", "mask_path", classes=["bg", "fg"])
    frame = pd.DataFrame({"mask_path": ["a.png", None]})
    with pytest.raises(DataError, match=r"region.*missing.*mask_path"):
        encoder.fit(frame)
    encoder.fit(frame.iloc[:1])
    with pytest.raises(DataError, match=r"region.*missing.*mask_path"):
        encoder.validate(frame)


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


def test_mask_encoder_preserves_16bit_indices_and_rejects_paletted_rgb_and_out_of_range(tmp_path: Path) -> None:
    arr16 = np.array([[0, 1, 2], [2, 1, 65535]], dtype=np.uint16)
    cv2.imwrite(str(tmp_path / "m16.png"), arr16)
    enc = MaskEncoder(name="seg", column="mask", classes=["bg", "cat", "dog"], root_dir=tmp_path, ignore_index=65535)
    aux = MaskInputEncoder("mask", root_dir=tmp_path)
    for encoder in (enc, aux):
        raw16 = encoder.load({"mask": "m16.png"})
        assert raw16.dtype == np.uint16
        assert encoder.encode(raw16).tolist() == [[0, 1, 2], [2, 1, 65535]]

    pal = Image.fromarray(np.array([[0, 1]], dtype=np.uint8), mode="P")
    pal.putpalette([0, 0, 0, 255, 0, 0] + [0] * 762)
    pal.save(tmp_path / "pal.png")
    with pytest.raises(DataError, match="single-channel integer"):
        enc.load({"mask": "pal.png"})

    Image.fromarray(np.zeros((2, 2, 3), dtype=np.uint8), mode="RGB").save(tmp_path / "rgb.png")
    for encoder in (enc, aux):
        with pytest.raises(DataError, match="single-channel integer"):
            encoder.load({"mask": "rgb.png"})

    # Out-of-range pixel values fail on encode unless declared as ignore_index.
    Image.fromarray(np.array([[0, 255]], dtype=np.uint8), mode="L").save(tmp_path / "ignore.png")
    with pytest.raises(DataError, match="out-of-range class index 255"):
        enc.encode(enc.load({"mask": "ignore.png"}))
    with pytest.raises(DataError, match="out-of-range class index 3"):
        enc.encode(np.array([[0, 3]], dtype=np.int64))
    with pytest.raises(DataError, match="floating-point"):
        enc.encode(np.array([[0.0, 0.9, 1.7]], dtype=np.float32))

    with_ignore = MaskEncoder(
        name="seg", column="mask", classes=["bg", "cat", "dog"], ignore_index=255, root_dir=tmp_path
    )
    assert with_ignore.encode(with_ignore.load({"mask": "ignore.png"})).tolist() == [[0, 255]]
