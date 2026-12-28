"""Image resizing, union mask downscaling, and compact data-URI encoding."""

from __future__ import annotations

import base64
import io
from typing import Final, Literal

import numpy as np
from PIL import Image as PilImage

type ImageFormat = Literal["webp", "jpeg", "png"]

_MIME_TYPES: Final[dict[ImageFormat, str]] = {
    "webp": "image/webp",
    "jpeg": "image/jpeg",
    "png": "image/png",
}

_PIL_FORMATS: Final[dict[ImageFormat, str]] = {
    "webp": "WEBP",
    "jpeg": "JPEG",
    "png": "PNG",
}


def shrunk_to(width: int, height: int, max_side: int | None) -> tuple[int, int] | None:
    """Compute target ``(width, height)`` to fit within ``max_side``, or ``None`` if unchanged.

    Used identically for images and their mask overlays so both land on the same pixel grid.

    Args:
        width (int): Source width in pixels (must be positive).
        height (int): Source height in pixels (must be positive).
        max_side (int | None): Maximum allowed length of the longer edge, or ``None`` to keep size.
    """
    if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
        raise ValueError(f"width must be a positive int; got {width!r}.")
    if isinstance(height, bool) or not isinstance(height, int) or height <= 0:
        raise ValueError(f"height must be a positive int; got {height!r}.")
    if max_side is None:
        return None
    if isinstance(max_side, bool) or not isinstance(max_side, int) or max_side < 1:
        raise ValueError(f"max_side must be a positive int or None; got {max_side!r}.")
    longest = max(width, height)
    if longest <= max_side:
        return None
    scale = max_side / longest
    return max(1, round(width * scale)), max(1, round(height * scale))


def covered_down(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Shrink a 2D boolean mask with logical OR per block so thin features survive.

    Averaging invents partial occupancy and nearest-neighbor sampling can erase 1-pixel borders;
    union downscaling keeps any target pixel whose source block contained a true value.

    Args:
        mask (np.ndarray): 2D boolean array of shape ``[H, W]``.
        size (tuple[int, int]): Target ``(width, height)`` with positive integers.
    """
    if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_ or mask.ndim != 2:
        shape_info = getattr(mask, "shape", None)
        dtype_info = getattr(mask, "dtype", type(mask).__name__)
        raise ValueError(f"mask must be a 2D bool ndarray; got dtype={dtype_info}, shape={shape_info}.")
    if mask.shape[0] <= 0 or mask.shape[1] <= 0:
        raise ValueError(f"mask must have non-zero dimensions; got {mask.shape}.")
    width, height = size
    if width <= 0 or height <= 0:
        raise ValueError(f"size must be positive (width, height); got {size!r}.")
    return _covered(_covered(mask, axis=0, target=height), axis=1, target=width)


def _covered(mask: np.ndarray, axis: int, target: int) -> np.ndarray:
    length = int(mask.shape[axis])
    if target >= length:
        return mask
    starts = (np.arange(target) * length) // target
    return np.logical_or.reduceat(mask, starts, axis=axis)


def encode_photo_uri(
    pixels: np.ndarray,
    *,
    max_side: int | None = None,
    fmt: ImageFormat = "webp",
    quality: int = 82,
) -> str:
    """Encode a ``uint8 [H, W, 3]`` RGB array as a self-contained image data URI.

    Args:
        pixels (np.ndarray): RGB image array of shape ``[H, W, 3]`` and dtype ``uint8``.
        max_side (int | None): Optional longest-edge cap using Lanczos resampling.
        fmt (ImageFormat): Output format (``"webp"``, ``"jpeg"``, or ``"png"``).
        quality (int): Compression quality in ``[1, 100]`` for lossy formats.
    """
    if not isinstance(pixels, np.ndarray) or pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] != 3:
        shape_info = getattr(pixels, "shape", None)
        dtype_info = getattr(pixels, "dtype", type(pixels).__name__)
        raise ValueError(f"pixels must be uint8 [H, W, 3]; got dtype={dtype_info}, shape={shape_info}.")
    if pixels.shape[0] <= 0 or pixels.shape[1] <= 0:
        raise ValueError(f"pixels must have non-zero dimensions; got {pixels.shape}.")
    if fmt not in _MIME_TYPES:
        raise ValueError(f"Unsupported image format {fmt!r}; expected one of {tuple(_MIME_TYPES)}.")
    if isinstance(quality, bool) or not isinstance(quality, int) or not (1 <= quality <= 100):
        raise ValueError(f"quality must be an int in [1, 100]; got {quality!r}.")

    image = PilImage.fromarray(pixels, mode="RGB")
    target = shrunk_to(int(pixels.shape[1]), int(pixels.shape[0]), max_side)
    if target is not None:
        image = image.resize(target, resample=PilImage.Resampling.LANCZOS)

    buffer = io.BytesIO()
    if fmt == "png":
        image.save(buffer, format=_PIL_FORMATS[fmt], optimize=True)
    else:
        image.save(buffer, format=_PIL_FORMATS[fmt], quality=quality)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:{_MIME_TYPES[fmt]};base64,{encoded}"


def encode_rgba_png_uri(rgba: np.ndarray) -> str:
    """Encode a ``uint8 [H, W, 4]`` RGBA array as a lossless PNG data URI.

    Args:
        rgba (np.ndarray): RGBA image array of shape ``[H, W, 4]`` and dtype ``uint8``.
    """
    if not isinstance(rgba, np.ndarray) or rgba.dtype != np.uint8 or rgba.ndim != 3 or rgba.shape[2] != 4:
        shape_info = getattr(rgba, "shape", None)
        dtype_info = getattr(rgba, "dtype", type(rgba).__name__)
        raise ValueError(f"rgba must be uint8 [H, W, 4]; got dtype={dtype_info}, shape={shape_info}.")
    if rgba.shape[0] <= 0 or rgba.shape[1] <= 0:
        raise ValueError(f"rgba must have non-zero dimensions; got {rgba.shape}.")

    buffer = io.BytesIO()
    PilImage.fromarray(rgba, mode="RGBA").save(buffer, format="PNG", optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"
