"""Unit tests for mlviz.html."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from mlviz.html import build_viewer_payload, render_html, save_html
from mlviz.labels import Classification, Classifications, Regression, Segmentation
from mlviz.sample import Dataset, FieldSchema, Image, Sample


def _img(h: int = 16, w: int = 24, source: str | None = None) -> Image:
    pixels = np.full((h, w, 3), 120, dtype=np.uint8)
    return Image(pixels=pixels, source=source)


def test_build_viewer_payload_groups_palettes_and_metadata() -> None:
    mask_a = np.zeros((16, 24), dtype=np.bool_)
    mask_a[2:10, 4:16] = True
    mask_b = np.zeros((16, 24), dtype=np.bool_)
    mask_b[4:12, 6:18] = True

    ds = Dataset(
        name="pets-val",
        schema={
            "species/gt": FieldSchema(classes=("cat", "dog"), group="species", palette_key="species"),
            "species/pred": FieldSchema(classes=("cat", "dog"), group="species", palette_key="species"),
            "mask/gt": FieldSchema(group="mask", palette_key="mask"),
            "mask/pred": FieldSchema(group="mask", palette_key="mask"),
        },
        samples=[
            Sample(
                id="s1",
                image=_img(source="a.jpg"),
                fields={
                    "species/gt": Classification("cat"),
                    "species/pred": Classification("dog", confidence=0.81),
                    "mask/gt": Segmentation({"pet": mask_a}),
                    "mask/pred": Segmentation({"pet": mask_b}),
                    "attrs": Classifications((Classification("indoor"),)),
                    "age": Regression(2.5),
                },
                metadata={"iou": 0.62, "correct": False, "split": "val"},
                tags=("mistake", "val"),
            ),
            Sample(
                id="s2",
                image=_img(source="b.jpg"),
                fields={
                    "species/gt": Classification("dog"),
                    "species/pred": Classification("dog", confidence=0.99),
                    "age": Regression(5.0),
                },
                metadata={"iou": float("nan"), "correct": True, "split": "val"},
                tags=("val",),
            ),
        ],
    )

    payload = build_viewer_payload(ds, max_side=16)
    # Must serialize strictly without NaN/Infinity tokens.
    dumped = json.dumps(payload, allow_nan=False)
    assert "NaN" in dumped

    assert payload["title"] == "pets-val"
    assert payload["sample_count"] == 2
    assert payload["tags"] == [{"name": "mistake", "count": 1}, {"name": "val", "count": 2}]

    # Verify grouped fields and short labels.
    species_group = next(g for g in payload["groups"] if g["group"] == "species")
    assert [f["short_label"] for f in species_group["fields"]] == ["gt", "pred"]

    # Shared palette key produces identical colors for gt and pred.
    gt_cat = next(leaf for leaf in species_group["fields"][0]["leaves"] if leaf["leaf"] == "cat")
    pred_dog = next(leaf for leaf in species_group["fields"][1]["leaves"] if leaf["leaf"] == "dog")
    assert gt_cat["color"] != pred_dog["color"]

    mask_group = next(g for g in payload["groups"] if g["group"] == "mask")
    assert mask_group["fields"][0]["leaves"][0]["color"] == mask_group["fields"][1]["leaves"][0]["color"]

    # Ungrouped field keeps group=None.
    attrs_group = next(g for g in payload["groups"] if g["group"] is None and g["fields"][0]["name"] == "attrs")
    assert attrs_group["fields"][0]["short_label"] == "attrs"

    # Metadata schema inference and NaN sanitization.
    meta_by_key = {item["key"]: item for item in payload["metadata_schema"]}
    assert meta_by_key["iou"] == {
        "key": "iou",
        "type": "number",
        "has_non_finite": True,
        "min": 0.62,
        "max": 0.62,
    }
    assert meta_by_key["correct"] == {"key": "correct", "type": "boolean", "options": ["true", "false"]}
    assert meta_by_key["split"] == {"key": "split", "type": "string", "options": ["val"]}

    sample2 = payload["samples"][1]
    assert sample2["metadata"]["iou"] is None
    assert sample2["metadata_display"]["iou"] == "NaN"
    assert sample2["width"] == 16
    assert sample2["height"] == 11


def test_build_viewer_payload_empty_dataset() -> None:
    payload = build_viewer_payload(Dataset(name="empty"))
    assert payload == {
        "title": "empty",
        "sample_count": 0,
        "groups": [],
        "tags": [],
        "metadata_schema": [],
        "samples": [],
    }


def test_render_html_is_self_contained_and_escapes_script_tags() -> None:
    evil = "</script><script>alert(1)</script>"
    ds = Dataset(
        name=evil,
        samples=[
            Sample(
                id="item-1",
                image=_img(source=evil),
                fields={"label": Classification(evil)},
            )
        ],
    )
    html_doc = render_html(ds)
    assert html_doc.startswith("<!doctype html>")
    # Zero external URLs (no CDN scripts/stylesheets/images).
    assert not re.search(r'(src|href)\s*=\s*["\']https?://', html_doc)
    # Raw </script> injection must never appear inside JSON data block.
    match = re.search(r'<script id="mlviz-data" type="application/json">(.*?)</script>', html_doc, re.DOTALL)
    assert match is not None
    raw_json = match.group(1)
    assert "</script>" not in raw_json.lower()
    parsed = json.loads(raw_json)
    assert parsed["title"] == evil
    assert parsed["samples"][0]["source"] == evil


def test_save_html_creates_parents_and_writes_utf8(tmp_path: Path) -> None:
    ds = Dataset(name="demo", samples=[Sample(id="s1", image=_img())])
    out = tmp_path / "nested" / "report.html"
    returned = save_html(ds, out)
    assert returned == out
    assert out.exists()
    content = out.read_text(encoding="utf-8")
    assert "demo" in content
    assert "mlviz-data" in content


def test_build_viewer_payload_checks_segmentation_aspect_ratio() -> None:
    mismatched_mask = np.ones((180, 180), dtype=np.bool_)
    bad_ds = Dataset(
        name="bad-aspect",
        samples=[
            Sample(
                id="sample-42",
                image=_img(h=180, w=320),
                fields={"mask/pred": Segmentation({"pet": mismatched_mask})},
            )
        ],
    )
    with pytest.raises(ValueError, match=r"sample-42.*mask/pred.*\(180, 180\).*\(180, 320\)"):
        build_viewer_payload(bad_ds)

    # Half-resolution mask with identical aspect ratio stays valid.
    scaled_mask = np.ones((90, 160), dtype=np.bool_)
    ok_ds = Dataset(
        name="ok-aspect",
        samples=[
            Sample(
                id="sample-7",
                image=_img(h=180, w=320),
                fields={"mask/pred": Segmentation({"pet": scaled_mask})},
            )
        ],
    )
    payload = build_viewer_payload(ok_ds)
    assert payload["sample_count"] == 1
    assert len(payload["samples"][0]["overlays"]) == 1
