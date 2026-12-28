"""Unit tests for mlviz.sample."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image as PilImage

from mlviz.labels import Classification, Classifications, Regression, Segmentation
from mlviz.sample import Dataset, FieldSchema, Image, Sample


def _make_image(height: int = 8, width: int = 12, source: str | None = None) -> Image:
    return Image(pixels=np.zeros((height, width, 3), dtype=np.uint8), source=source)


class TestImage:
    def test_dimensions_and_size(self) -> None:
        img = _make_image(height=10, width=20, source="a.png")
        assert img.height == 10
        assert img.width == 20
        assert img.size == (20, 10)
        assert img.source == "a.png"

    def test_from_path_converts_grayscale_to_rgb(self, tmp_path: Path) -> None:
        path = tmp_path / "gray.png"
        PilImage.fromarray(np.full((6, 9), 128, dtype=np.uint8), mode="L").save(path)
        loaded = Image.from_path(path)
        assert loaded.pixels.dtype == np.uint8
        assert loaded.pixels.shape == (6, 9, 3)
        assert loaded.source == str(path)
        assert int(loaded.pixels[0, 0, 0]) == 128

    def test_from_path_source_override(self, tmp_path: Path) -> None:
        path = tmp_path / "rgb.png"
        PilImage.fromarray(np.zeros((4, 4, 3), dtype=np.uint8), mode="RGB").save(path)
        loaded = Image.from_path(path, source="custom://item/1")
        assert loaded.source == "custom://item/1"

    def test_rejects_invalid_pixels(self) -> None:
        with pytest.raises(ValueError, match="uint8"):
            Image(pixels=np.zeros((4, 4, 3), dtype=np.float32))
        with pytest.raises(ValueError, match="uint8"):
            Image(pixels=np.zeros((4, 4, 4), dtype=np.uint8))
        with pytest.raises(ValueError, match="non-zero"):
            Image(pixels=np.zeros((0, 4, 3), dtype=np.uint8))


class TestSample:
    def test_deduplicates_tags_preserving_order(self) -> None:
        sample = Sample(
            image=_make_image(),
            fields={"gt": Classification("cat")},
            metadata={"iou": 0.75, "ok": True, "split": "val", "epoch": 1},
            tags=("hard", "val", "hard", "edge"),
            id="s1",
        )
        assert sample.tags == ("hard", "val", "edge")
        assert sample.id == "s1"

    def test_rejects_invalid_field_value(self) -> None:
        with pytest.raises(TypeError, match="Label"):
            Sample(image=_make_image(), fields={"bad": "not-a-label"})  # type: ignore[dict-item]

    def test_rejects_non_scalar_metadata(self) -> None:
        with pytest.raises(TypeError, match="scalar"):
            Sample(image=_make_image(), metadata={"bad": [1, 2]})  # type: ignore[dict-item]

    def test_rejects_empty_tag(self) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            Sample(image=_make_image(), tags=("",))


class TestDataset:
    def test_collection_operations_and_introspection(self) -> None:
        s1 = Sample(
            image=_make_image(),
            fields={
                "species_gt": Classification("cat"),
                "tags_gt": Classifications((Classification("indoor"),)),
                "mask_gt": Segmentation({"pet": np.ones((8, 12), dtype=np.bool_)}),
                "age_gt": Regression(2.5),
            },
            metadata={"iou": 0.8, "mae": 0.5},
            tags=("train", "clean"),
        )
        s2 = Sample(
            image=_make_image(),
            fields={
                "species_pred": Classification("dog"),
                "mask_pred": Segmentation({"border": np.ones((8, 12), dtype=np.bool_)}),
            },
            metadata={"mae": 1.2, "note": "miss"},
            tags=("hard", "clean"),
        )
        ds = Dataset(
            name="pets",
            schema={
                "species_gt": FieldSchema(classes=("cat", "dog", "bird"), palette_key="species"),
                "species_pred": FieldSchema(palette_key="species"),
                "mask_gt": FieldSchema(group="mask", palette_key="mask"),
                "mask_pred": FieldSchema(group="mask", palette_key="mask"),
            },
        )
        ds.add(s1)
        ds.extend([s2])

        assert len(ds) == 2
        assert ds[0] is s1
        assert ds[0:1] == [s1]
        assert list(ds) == [s1, s2]

        assert ds.field_names() == (
            "species_gt",
            "species_pred",
            "mask_gt",
            "mask_pred",
            "tags_gt",
            "age_gt",
        )
        assert ds.field_classes("species_gt") == ("bird", "cat", "dog")
        assert ds.field_classes("tags_gt") == ("indoor",)
        assert ds.field_classes("age_gt") == ()
        assert ds.tag_names() == ("clean", "hard", "train")
        assert ds.metadata_keys() == ("iou", "mae", "note")

        palettes = ds.resolve_palettes()
        assert palettes["species_gt"] == palettes["species_pred"]
        assert set(palettes["species_gt"]) == {"bird", "cat", "dog"}
        assert palettes["mask_gt"] == palettes["mask_pred"]
        assert set(palettes["mask_gt"]) == {"border", "pet"}
        assert "tags_gt" in palettes
        assert "age_gt" not in palettes

    def test_field_schema_validation(self) -> None:
        with pytest.raises(TypeError, match="must be a tuple"):
            FieldSchema(classes=["cat"])  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="non-empty"):
            FieldSchema(palette_key=" ")
