"""Unit tests for mlviz.renderers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pytest

from mlviz.labels import Classification, Classifications, Label, Regression, Segmentation
from mlviz.palette import FALLBACK_COLOR, NEUTRAL_COLOR, ink
from mlviz.renderers import (
    EMPTY_LEAF,
    SCALAR_LEAF,
    BadgeItem,
    RenderContext,
    RenderedField,
    default_registry,
    format_number,
    layer_key,
)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0.0, "0"),
        (-0.0, "0"),
        (3.0, "3"),
        (1.25, "1.25"),
        (0.12349, "0.123"),
        (1.5e-5, "1.50e-05"),
        (2.5e6, "2.50e+06"),
        (float("nan"), "NaN"),
        (float("inf"), "Inf"),
        (float("-inf"), "-Inf"),
    ],
)
def test_format_number(value: float, expected: str) -> None:
    assert format_number(value) == expected


def test_render_classification_and_fallback_color() -> None:
    reg = default_registry()
    ctx = RenderContext(field="species", colors={"cat": "#2288cc"})
    rendered = reg.render(Classification("cat", confidence=0.92), ctx)
    assert rendered.overlays == ()
    assert len(rendered.badges) == 1
    badge = rendered.badges[0]
    assert badge.key == layer_key("species", "cat")
    assert badge.color == "#2288cc"
    assert badge.ink_color == ink("#2288cc")
    assert badge.confidence == 0.92

    fallback = reg.render(Classification("unknown"), ctx).badges[0]
    assert fallback.color == FALLBACK_COLOR
    assert fallback.confidence is None


def test_render_classifications_multiple_badges() -> None:
    reg = default_registry()
    ctx = RenderContext(field="attrs", colors={"indoor": "#11aa44"})
    rendered = reg.render(
        Classifications((Classification("indoor", 0.8), Classification("blurry"))),
        ctx,
    )
    assert rendered.overlays == ()
    assert [b.leaf for b in rendered.badges] == ["indoor", "blurry"]
    assert rendered.badges[0].color == "#11aa44"
    assert rendered.badges[1].color == FALLBACK_COLOR


def test_render_empty_classifications_produces_none_badge() -> None:
    reg = default_registry()
    ctx = RenderContext(field="attrs", colors={"indoor": "#11aa44"})
    rendered = reg.render(Classifications(()), ctx)
    assert rendered.overlays == ()
    assert len(rendered.badges) == 1
    badge = rendered.badges[0]
    assert badge.key == layer_key("attrs", EMPTY_LEAF)
    assert badge.leaf == EMPTY_LEAF
    assert badge.kind == "empty"
    assert badge.text == "none"
    assert badge.color == FALLBACK_COLOR
    assert badge.confidence is None


def test_render_regression_scalar_and_multi() -> None:
    reg = default_registry()
    ctx = RenderContext(field="age", colors={})
    scalar = reg.render(Regression(4.5), ctx)
    assert len(scalar.badges) == 1
    assert scalar.badges[0].leaf == SCALAR_LEAF
    assert scalar.badges[0].text == "4.5"
    assert scalar.badges[0].color == NEUTRAL_COLOR

    multi_ctx = RenderContext(field="anchor", colors={})
    multi = reg.render(Regression({"x": 1.25, "y": 3.0}), multi_ctx)
    assert [b.leaf for b in multi.badges] == ["x", "y"]
    assert [b.text for b in multi.badges] == ["x: 1.25", "y: 3"]


def test_render_segmentation_produces_overlay_data_uris() -> None:
    reg = default_registry()
    mask = np.zeros((16, 16), dtype=np.bool_)
    mask[4:12, 4:12] = True
    ctx = RenderContext(field="mask", colors={"pet": "#cc4422"}, max_side=8)
    rendered = reg.render(Segmentation({"pet": mask}), ctx)
    assert rendered.badges == ()
    assert len(rendered.overlays) == 1
    layer = rendered.overlays[0]
    assert layer.key == layer_key("mask", "pet")
    assert layer.kind == "mask"
    assert layer.color == "#cc4422"
    assert layer.uri.startswith("data:image/png;base64,")


def test_custom_label_registration_on_copied_registry() -> None:
    @dataclass(frozen=True, slots=True)
    class CustomScore(Label):
        kind: ClassVar[str] = "custom"
        note: str

    base = default_registry()
    with pytest.raises(TypeError, match="CustomScore"):
        base.render(CustomScore("ok"), RenderContext(field="custom", colors={}))

    def render_custom(label: CustomScore, ctx: RenderContext) -> RenderedField:
        return RenderedField(
            badges=(
                BadgeItem(
                    key=layer_key(ctx.field, "note"),
                    field=ctx.field,
                    leaf="note",
                    kind="custom",
                    text=label.note,
                    color=NEUTRAL_COLOR,
                    ink_color=ink(NEUTRAL_COLOR),
                ),
            )
        )

    custom = base.copy()
    custom.register(CustomScore, render_custom)
    rendered = custom.render(CustomScore("verified"), RenderContext(field="custom", colors={}))
    assert rendered.badges[0].text == "verified"
    # Base registry remains unmodified.
    with pytest.raises(TypeError, match="CustomScore"):
        base.render(CustomScore("ok"), RenderContext(field="custom", colors={}))


def test_register_rejects_non_label_type() -> None:
    reg = default_registry()
    with pytest.raises(TypeError, match="Label subclass"):
        reg.register(str, lambda label, ctx: RenderedField())  # type: ignore[type-var]
