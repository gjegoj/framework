"""Deterministic per-field colors with guaranteed text contrast.

Masks and legend swatches need hues that separate quickly at a glance (mid lightness), whereas
small text needs high contrast against light or dark grounds. Every class keeps one hue identity
derived from its field key and sorted class vocabulary, while ``ink()`` re-emits that hue at a
fixed dark lightness proven to meet WCAG AA (>= 4.5:1) against white across the full hue circle.
"""

from __future__ import annotations

import colorsys
import re
import zlib
from collections.abc import Sequence
from typing import Final

GOLDEN_ANGLE: Final = 137.508
"""Successive hues stay maximally separated at any class count."""

NEUTRAL_COLOR: Final = "#607d8b"
"""Neutral color for non-categorical annotations such as scalar regression."""

FALLBACK_COLOR: Final = "#888888"
"""Visible neutral fallback for an item missing from its palette."""

INK_LIGHTNESS: Final = 0.28
"""Lightness that clears WCAG AA contrast (>= 4.5:1) against white at every hue."""

_SATURATION: Final = 0.62
_LIGHTNESS: Final = 0.52
_HEX_PATTERN: Final = re.compile(r"^#?[0-9a-fA-F]{6}$")


def field_palette(key: str, classes: Sequence[str]) -> dict[str, str]:
    """Map each class name to a reproducible hex color offset by ``key``.

    Class names are deduplicated and sorted before spacing by ``GOLDEN_ANGLE`` so reordering a
    class list cannot recolor an existing report.

    Args:
        key (str): Stable identifier used to offset the starting hue on the color wheel.
        classes (Sequence[str]): Class names to assign colors to.

    Returns:
        dict[str, str]: Mapping from class name to lowercase ``"#rrggbb"`` color.
    """
    offset = zlib.crc32(key.encode("utf-8")) % 360
    unique_sorted = sorted(dict.fromkeys(classes))
    return {name: _hsl_hex((offset + index * GOLDEN_ANGLE) % 360) for index, name in enumerate(unique_sorted)}


def ink(hex_color: str) -> str:
    """Re-emit ``hex_color`` at ``INK_LIGHTNESS`` for legible text on white (or white text on it)."""
    red, green, blue = hex_to_rgb(hex_color)
    hue, _, saturation = colorsys.rgb_to_hls(red / 255.0, green / 255.0, blue / 255.0)
    return _rgb_to_hex(*colorsys.hls_to_rgb(hue, INK_LIGHTNESS, saturation))


def hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    """Parse a strict 6-digit hex color string (with optional leading ``#``) into RGB integers."""
    if not isinstance(hex_color, str) or not _HEX_PATTERN.match(hex_color):
        raise ValueError(f"Expected a 6-digit hex color '#rrggbb'; got {hex_color!r}.")
    digits = hex_color.lstrip("#")
    return int(digits[0:2], 16), int(digits[2:4], 16), int(digits[4:6], 16)


def contrast_ratio(hex_a: str, hex_b: str) -> float:
    """Compute the WCAG 2.1 contrast ratio between two ``#rrggbb`` colors."""
    lum_a = _relative_luminance(hex_a)
    lum_b = _relative_luminance(hex_b)
    lighter, darker = (lum_a, lum_b) if lum_a >= lum_b else (lum_b, lum_a)
    return (lighter + 0.05) / (darker + 0.05)


def _relative_luminance(hex_color: str) -> float:
    channels = (_linearize(channel / 255.0) for channel in hex_to_rgb(hex_color))
    red, green, blue = channels
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def _linearize(value: float) -> float:
    if value <= 0.03928:
        return value / 12.92
    return float(((value + 0.055) / 1.055) ** 2.4)


def _hsl_hex(hue_degrees: float) -> str:
    return _rgb_to_hex(*colorsys.hls_to_rgb(hue_degrees / 360.0, _LIGHTNESS, _SATURATION))


def _rgb_to_hex(red: float, green: float, blue: float) -> str:
    return f"#{round(red * 255):02x}{round(green * 255):02x}{round(blue * 255):02x}"
