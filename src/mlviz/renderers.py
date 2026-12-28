"""Extensible label renderers separating canvas overlays from card badges."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Final, cast

from mlviz.labels import Classification, Classifications, Label, Regression, Segmentation
from mlviz.overlays import mask_overlay_uri
from mlviz.palette import FALLBACK_COLOR, NEUTRAL_COLOR, hex_to_rgb, ink

LAYER_SEPARATOR: Final = "::"
SCALAR_LEAF: Final = "value"
EMPTY_LEAF: Final = "none"


def layer_key(field: str, leaf: str) -> str:
    """Build the flat identifier linking sidebar toggles, card badges, and mask layers."""
    return f"{field}{LAYER_SEPARATOR}{leaf}"


def format_number(value: float) -> str:
    """Format a float concisely for compact UI readouts without losing extreme magnitudes."""
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "Inf" if value > 0 else "-Inf"
    magnitude = abs(value)
    if (0.0 < magnitude < 1e-3) or magnitude >= 1e6:
        return f"{value:.2e}"
    formatted = f"{value:.3f}".rstrip("0").rstrip(".")
    return "0" if formatted in {"", "-0"} else formatted


@dataclass(frozen=True, slots=True)
class RenderContext:
    """Display context passed to every label renderer.

    Args:
        field (str): Name of the sample field being rendered.
        colors (Mapping[str, str]): Resolved ``class_name -> "#rrggbb"`` palette for the field.
        max_side (int | None): Optional longest-edge cap matching the encoded base photo.
    """

    field: str
    colors: Mapping[str, str]
    max_side: int | None = None


@dataclass(frozen=True, slots=True)
class CanvasLayer:
    """Transparent spatial layer drawn directly over the sample image.

    Args:
        key (str): Unique layer identifier (``field::leaf``).
        field (str): Owning sample field name.
        leaf (str): Leaf label name (for example, segmentation class name).
        kind (str): Visual layer kind (for example, ``"mask"``).
        color (str): Base ``"#rrggbb"`` display color for swatches and rims.
        uri (str): Self-contained PNG data URI aligned to the resized image grid.
    """

    key: str
    field: str
    leaf: str
    kind: str
    color: str
    uri: str


@dataclass(frozen=True, slots=True)
class BadgeItem:
    """Non-spatial annotation rendered in the card metadata body below the image.

    Args:
        key (str): Unique layer identifier (``field::leaf``).
        field (str): Owning sample field name.
        leaf (str): Leaf label name used for grouping and toggling.
        kind (str): Visual badge kind (for example, ``"classification"`` or ``"regression"``).
        text (str): Human-readable badge text.
        color (str): Base ``"#rrggbb"`` display color.
        ink_color (str): High-contrast variant of ``color`` for readable text on light chips.
        confidence (float | None): Optional finite confidence score.
    """

    key: str
    field: str
    leaf: str
    kind: str
    text: str
    color: str
    ink_color: str
    confidence: float | None = None


@dataclass(frozen=True, slots=True)
class RenderedField:
    """Output produced by rendering one ``Label`` for a single sample field."""

    overlays: tuple[CanvasLayer, ...] = ()
    badges: tuple[BadgeItem, ...] = ()


type LabelRenderer = Callable[[Label, RenderContext], RenderedField]


class RendererRegistry:
    """Dispatch table mapping ``Label`` subclasses to renderer callables.

    Registering a custom ``Label`` subclass keeps ``html.py`` closed to modification when new
    annotation types (such as detections, keypoints, or polylines) are added.
    """

    def __init__(self) -> None:
        self._renderers: dict[type[Label], LabelRenderer] = {}

    def register[T: Label](self, label_type: type[T], renderer: Callable[[T, RenderContext], RenderedField]) -> None:
        """Register or override the renderer for ``label_type``."""
        if not isinstance(label_type, type) or not issubclass(label_type, Label):
            raise TypeError(f"label_type must be a Label subclass; got {label_type!r}.")
        self._renderers[label_type] = cast(LabelRenderer, renderer)

    def copy(self) -> RendererRegistry:
        """Return an independent shallow copy for local customization."""
        clone = RendererRegistry()
        clone._renderers = dict(self._renderers)
        return clone

    def render(self, label: Label, context: RenderContext) -> RenderedField:
        """Render ``label`` by walking its MRO to find the closest registered renderer."""
        for cls in type(label).__mro__:
            renderer = self._renderers.get(cls)
            if renderer is not None:
                return renderer(label, context)
        registered = ", ".join(cls.__name__ for cls in self._renderers) or "none"
        raise TypeError(f"No renderer registered for {type(label).__name__}; registered types: {registered}.")


def _render_classification(label: Classification, context: RenderContext) -> RenderedField:
    color = context.colors.get(label.label, FALLBACK_COLOR)
    badge = BadgeItem(
        key=layer_key(context.field, label.label),
        field=context.field,
        leaf=label.label,
        kind=label.kind,
        text=label.label,
        color=color,
        ink_color=ink(color),
        confidence=label.confidence,
    )
    return RenderedField(badges=(badge,))


def _render_classifications(label: Classifications, context: RenderContext) -> RenderedField:
    if not label.classifications:
        empty = BadgeItem(
            key=layer_key(context.field, EMPTY_LEAF),
            field=context.field,
            leaf=EMPTY_LEAF,
            kind="empty",
            text=EMPTY_LEAF,
            color=FALLBACK_COLOR,
            ink_color=ink(FALLBACK_COLOR),
        )
        return RenderedField(badges=(empty,))
    badges: list[BadgeItem] = []
    for item in label.classifications:
        color = context.colors.get(item.label, FALLBACK_COLOR)
        badges.append(
            BadgeItem(
                key=layer_key(context.field, item.label),
                field=context.field,
                leaf=item.label,
                kind=label.kind,
                text=item.label,
                color=color,
                ink_color=ink(color),
                confidence=item.confidence,
            )
        )
    return RenderedField(badges=tuple(badges))


def _render_regression(label: Regression, context: RenderContext) -> RenderedField:
    neutral_ink = ink(NEUTRAL_COLOR)
    if not isinstance(label.value, dict):
        badge = BadgeItem(
            key=layer_key(context.field, SCALAR_LEAF),
            field=context.field,
            leaf=SCALAR_LEAF,
            kind=label.kind,
            text=format_number(label.value),
            color=NEUTRAL_COLOR,
            ink_color=neutral_ink,
        )
        return RenderedField(badges=(badge,))

    badges = tuple(
        BadgeItem(
            key=layer_key(context.field, name),
            field=context.field,
            leaf=name,
            kind=label.kind,
            text=f"{name}: {format_number(val)}",
            color=NEUTRAL_COLOR,
            ink_color=neutral_ink,
        )
        for name, val in label.value.items()
    )
    return RenderedField(badges=badges)


def _render_segmentation(label: Segmentation, context: RenderContext) -> RenderedField:
    overlays = tuple(
        CanvasLayer(
            key=layer_key(context.field, class_name),
            field=context.field,
            leaf=class_name,
            kind="mask",
            color=(color := context.colors.get(class_name, FALLBACK_COLOR)),
            uri=mask_overlay_uri(mask, hex_to_rgb(color), max_side=context.max_side),
        )
        for class_name, mask in label.masks.items()
    )
    return RenderedField(overlays=overlays)


def default_registry() -> RendererRegistry:
    """Create a fresh ``RendererRegistry`` loaded with all built-in label renderers."""
    registry = RendererRegistry()
    registry.register(Classification, _render_classification)
    registry.register(Classifications, _render_classifications)
    registry.register(Regression, _render_regression)
    registry.register(Segmentation, _render_segmentation)
    return registry
