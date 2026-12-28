"""Transparent mask overlay rendering with translucent fill and double-rim edges."""

from __future__ import annotations

from typing import Final, cast

import numpy as np

from mlviz.media import covered_down, encode_rgba_png_uri, shrunk_to

FILL_ALPHA: Final = 78
"""Translucent interior wash (~30% opacity) so underlying image pixels remain readable."""

RIM_ALPHA: Final = 235
"""Near-opaque rim alpha so region edges remain crisp over busy backgrounds."""

_BLACK: Final = (0, 0, 0)


def _validate_byte(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not (0 <= value <= 255):
        raise ValueError(f"{name} must be an int in [0, 255]; got {value!r}.")
    return value


def render_mask_rgba(
    mask: np.ndarray,
    rgb: tuple[int, int, int],
    *,
    max_side: int | None = None,
    fill_alpha: int = FILL_ALPHA,
    rim_alpha: int = RIM_ALPHA,
) -> np.ndarray:
    """Render a boolean ``[H, W]`` mask into an RGBA overlay with inner and outer rims.

    The mask is resized to display dimensions *before* computing rims so 1-pixel borders never
    disappear during downscaling. The outer black rim keeps edges visible when the class color
    matches the underlying photograph.

    Args:
        mask (np.ndarray): 2D boolean mask of shape ``[H, W]``.
        rgb (tuple[int, int, int]): Class RGB color with each channel in ``[0, 255]``.
        max_side (int | None): Optional longest-edge cap using union downscaling.
        fill_alpha (int): Alpha channel value for the interior fill in ``[0, 255]``.
        rim_alpha (int): Alpha channel value for inner and outer rims in ``[0, 255]``.

    Returns:
        np.ndarray: ``uint8`` RGBA array of shape ``[h, w, 4]``.
    """
    if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_ or mask.ndim != 2:
        shape_info = getattr(mask, "shape", None)
        dtype_info = getattr(mask, "dtype", type(mask).__name__)
        raise ValueError(f"mask must be a 2D bool ndarray; got dtype={dtype_info}, shape={shape_info}.")
    if mask.shape[0] <= 0 or mask.shape[1] <= 0:
        raise ValueError(f"mask must have non-zero dimensions; got {mask.shape}.")
    if len(rgb) != 3:
        raise ValueError(f"rgb must be a 3-tuple of ints in [0, 255]; got {rgb!r}.")
    red = _validate_byte(rgb[0], "rgb[0]")
    green = _validate_byte(rgb[1], "rgb[1]")
    blue = _validate_byte(rgb[2], "rgb[2]")
    fill_a = _validate_byte(fill_alpha, "fill_alpha")
    rim_a = _validate_byte(rim_alpha, "rim_alpha")

    target = shrunk_to(int(mask.shape[1]), int(mask.shape[0]), max_side)
    shown = mask if target is None else covered_down(mask, target)
    inner_rim = shown & _neighbors_of(~shown, beyond_the_edge=True)
    outer_rim = ~shown & _neighbors_of(shown, beyond_the_edge=False)

    rgba = np.zeros((*shown.shape, 4), dtype=np.uint8)
    rgba[shown] = (red, green, blue, fill_a)
    rgba[inner_rim] = (red, green, blue, rim_a)
    rgba[outer_rim] = (*_BLACK, rim_a)
    return rgba


def mask_overlay_uri(
    mask: np.ndarray,
    rgb: tuple[int, int, int],
    *,
    max_side: int | None = None,
) -> str:
    """Render a boolean ``[H, W]`` mask directly as a transparent PNG data URI."""
    return encode_rgba_png_uri(render_mask_rgba(mask, rgb, max_side=max_side))


def _neighbors_of(mask: np.ndarray, *, beyond_the_edge: bool) -> np.ndarray:
    """Return pixels with a 4-connected neighbor in ``mask``, padded without wrap-around."""
    padded = np.pad(mask, 1, constant_values=beyond_the_edge)
    return cast("np.ndarray", padded[2:, 1:-1] | padded[:-2, 1:-1] | padded[1:-1, 2:] | padded[1:-1, :-2])
