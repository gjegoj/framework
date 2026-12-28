"""Unit tests for mlviz.media and mlviz.overlays."""

from __future__ import annotations

import base64
import io

import numpy as np
import pytest
from PIL import Image as PilImage

from mlviz.media import covered_down, encode_photo_uri, encode_rgba_png_uri, shrunk_to
from mlviz.overlays import FILL_ALPHA, RIM_ALPHA, mask_overlay_uri, render_mask_rgba


def _decode_data_uri(uri: str) -> tuple[str, PilImage.Image]:
    header, b64 = uri.split(",", 1)
    mime = header.removeprefix("data:").removesuffix(";base64")
    raw = base64.b64decode(b64)
    return mime, PilImage.open(io.BytesIO(raw))


class TestShrunkTo:
    def test_returns_none_when_within_bound(self) -> None:
        assert shrunk_to(100, 80, None) is None
        assert shrunk_to(100, 80, 100) is None
        assert shrunk_to(100, 80, 200) is None

    def test_preserves_aspect_ratio_and_clamps_to_at_least_one(self) -> None:
        assert shrunk_to(200, 100, 50) == (50, 25)
        assert shrunk_to(1000, 1, 10) == (10, 1)

    @pytest.mark.parametrize("w,h,cap", [(0, 10, 5), (10, -1, 5), (10, 10, 0), (True, 10, 5)])
    def test_rejects_invalid_dimensions(self, w: int, h: int, cap: int) -> None:
        with pytest.raises(ValueError):
            shrunk_to(w, h, cap)


class TestCoveredDown:
    def test_preserves_one_pixel_stripes(self) -> None:
        mask = np.zeros((512, 512), dtype=np.bool_)
        for col in range(0, 512, 16):
            mask[:, col] = True
        shrunk = covered_down(mask, (64, 64))
        assert shrunk.dtype == np.bool_
        assert shrunk.shape == (64, 64)
        # Every 16-pixel stride maps to one of every 2 columns at width 64 (32 lit columns).
        assert int(shrunk.any(axis=0).sum()) == 32

    def test_rejects_non_bool_mask(self) -> None:
        with pytest.raises(ValueError, match="2D bool ndarray"):
            covered_down(np.zeros((8, 8), dtype=np.uint8), (4, 4))


class TestEncoding:
    def test_encode_photo_uri_round_trips_all_formats(self) -> None:
        rng = np.random.default_rng(42)
        pixels = rng.integers(0, 256, size=(64, 96, 3), dtype=np.uint8)
        for fmt, expected_mime in (("webp", "image/webp"), ("jpeg", "image/jpeg"), ("png", "image/png")):
            uri = encode_photo_uri(pixels, max_side=48, fmt=fmt)  # type: ignore[arg-type]
            mime, img = _decode_data_uri(uri)
            assert mime == expected_mime
            assert img.size == (48, 32)

    def test_webp_is_smaller_than_png_for_textured_photo(self) -> None:
        rng = np.random.default_rng(7)
        # Smooth gradients + fine texture approximate natural photography better than pure white noise.
        y, x = np.mgrid[0:128, 0:128]
        base = np.stack(
            [(x * 2) % 256, (y * 2) % 256, (x + y) % 256],
            axis=-1,
        ).astype(np.int16)
        noise = rng.integers(-12, 13, size=base.shape, dtype=np.int16)
        pixels = np.clip(base + noise, 0, 255).astype(np.uint8)

        webp_uri = encode_photo_uri(pixels, fmt="webp", quality=82)
        png_uri = encode_photo_uri(pixels, fmt="png")
        assert len(webp_uri) < len(png_uri)

    def test_encode_rgba_png_uri_preserves_alpha(self) -> None:
        rgba = np.zeros((4, 4, 4), dtype=np.uint8)
        rgba[1:3, 1:3] = (20, 140, 220, 128)
        mime, img = _decode_data_uri(encode_rgba_png_uri(rgba))
        assert mime == "image/png"
        assert img.mode == "RGBA"
        assert np.array_equal(np.asarray(img), rgba)

    def test_rejects_invalid_inputs(self) -> None:
        pixels = np.zeros((4, 4, 3), dtype=np.uint8)
        with pytest.raises(ValueError, match="Unsupported"):
            encode_photo_uri(pixels, fmt="gif")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="quality"):
            encode_photo_uri(pixels, quality=0)
        with pytest.raises(ValueError, match="uint8"):
            encode_rgba_png_uri(pixels)


class TestOverlays:
    def test_fill_inner_and_outer_rims(self) -> None:
        mask = np.zeros((9, 9), dtype=np.bool_)
        mask[2:7, 2:7] = True
        color = (200, 50, 100)
        rgba = render_mask_rgba(mask, color)

        # Center pixel gets translucent class fill.
        assert tuple(int(v) for v in rgba[4, 4]) == (*color, FILL_ALPHA)
        # Inner edge pixel gets near-opaque class color.
        assert tuple(int(v) for v in rgba[2, 4]) == (*color, RIM_ALPHA)
        # Outside 4-neighbor gets near-opaque black outer rim.
        assert tuple(int(v) for v in rgba[1, 4]) == (0, 0, 0, RIM_ALPHA)
        # Distant background remains fully transparent.
        assert int(rgba[0, 0, 3]) == 0

    def test_no_wrap_around_at_image_edges(self) -> None:
        mask = np.zeros((6, 6), dtype=np.bool_)
        mask[0, 2] = True
        rgba = render_mask_rgba(mask, (10, 20, 30))
        # Top edge pixel gets inner rim (shape touches frame edge).
        assert tuple(int(v) for v in rgba[0, 2]) == (10, 20, 30, RIM_ALPHA)
        # Bottom row must stay completely transparent (no roll wrap-around).
        assert not rgba[-1, :, 3].any()

    def test_resizes_before_computing_rims(self) -> None:
        mask = np.zeros((20, 20), dtype=np.bool_)
        mask[4:16, 4:16] = True
        rgba = render_mask_rgba(mask, (50, 150, 250), max_side=10)
        assert rgba.shape == (10, 10, 4)
        # Both inner and outer rims exist cleanly at 10x10 display size.
        assert (rgba[:, :, 3] == RIM_ALPHA).any()
        assert (rgba[:, :, 3] == FILL_ALPHA).any()

    def test_mask_overlay_uri_decodes_to_matching_rgba(self) -> None:
        mask = np.zeros((8, 8), dtype=np.bool_)
        mask[2:6, 2:6] = True
        expected = render_mask_rgba(mask, (12, 34, 56))
        mime, img = _decode_data_uri(mask_overlay_uri(mask, (12, 34, 56)))
        assert mime == "image/png"
        assert np.array_equal(np.asarray(img), expected)

    def test_rejects_invalid_rgb(self) -> None:
        mask = np.zeros((4, 4), dtype=np.bool_)
        with pytest.raises(ValueError, match="rgb"):
            render_mask_rgba(mask, (0, 256, 0))
