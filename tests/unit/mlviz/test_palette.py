"""Unit tests for mlviz.palette."""

from __future__ import annotations

import colorsys

import pytest

from mlviz.palette import INK_LIGHTNESS, contrast_ratio, field_palette, hex_to_rgb, ink


def test_field_palette_is_deterministic_and_order_invariant() -> None:
    classes_a = ["zebra", "cat", "dog", "cat"]
    classes_b = ["dog", "zebra", "cat"]
    assert field_palette("breed", classes_a) == field_palette("breed", classes_b)
    assert len(field_palette("breed", classes_a)) == 3


def test_field_palette_differs_across_keys() -> None:
    classes = ["cat", "dog"]
    assert field_palette("species", classes) != field_palette("pet", classes)


def test_ink_meets_wcag_aa_across_full_hue_circle() -> None:
    for degrees in range(360):
        rgb = colorsys.hls_to_rgb(degrees / 360.0, 0.52, 0.62)
        base_hex = f"#{round(rgb[0] * 255):02x}{round(rgb[1] * 255):02x}{round(rgb[2] * 255):02x}"
        dark = ink(base_hex)
        assert contrast_ratio(dark, "#ffffff") >= 4.5, f"hue={degrees}, color={dark}"
        # Verify returned lightness matches INK_LIGHTNESS within 8-bit quantization.
        r, g, b = hex_to_rgb(dark)
        _, lightness, _ = colorsys.rgb_to_hls(r / 255.0, g / 255.0, b / 255.0)
        assert abs(lightness - INK_LIGHTNESS) < 0.02


@pytest.mark.parametrize("raw,expected", [("#ff00aa", (255, 0, 170)), ("0080ff", (0, 128, 255))])
def test_hex_to_rgb_valid(raw: str, expected: tuple[int, int, int]) -> None:
    assert hex_to_rgb(raw) == expected


@pytest.mark.parametrize("bad", ["", "#fff", "#12345", "#1234567", "#zzzzzz", "red"])
def test_hex_to_rgb_rejects_invalid(bad: str) -> None:
    with pytest.raises(ValueError, match="6-digit hex"):
        hex_to_rgb(bad)


def test_contrast_ratio_black_white() -> None:
    assert contrast_ratio("#000000", "#ffffff") == pytest.approx(21.0)
    assert contrast_ratio("#123456", "#123456") == pytest.approx(1.0)
