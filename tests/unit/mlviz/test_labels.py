"""Unit tests for mlviz.labels."""

from __future__ import annotations

import numpy as np
import pytest

from mlviz.labels import Classification, Classifications, Label, Regression, Segmentation


class TestClassification:
    def test_valid_and_coerces_int_confidence(self) -> None:
        item = Classification(label="cat", confidence=1)
        assert isinstance(item, Label)
        assert item.kind == "classification"
        assert item.label == "cat"
        assert item.confidence == 1.0
        assert isinstance(item.confidence, float)

    def test_none_confidence_allowed(self) -> None:
        item = Classification(label="dog")
        assert item.confidence is None

    @pytest.mark.parametrize("bad_label", ["", "   "])
    def test_rejects_empty_label(self, bad_label: str) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            Classification(label=bad_label)

    @pytest.mark.parametrize("bad_conf", [float("nan"), float("inf"), float("-inf")])
    def test_rejects_non_finite_confidence(self, bad_conf: float) -> None:
        with pytest.raises(ValueError, match="finite"):
            Classification(label="cat", confidence=bad_conf)

    def test_rejects_bool_confidence(self) -> None:
        with pytest.raises(TypeError, match="finite real number"):
            Classification(label="cat", confidence=True)


class TestClassifications:
    def test_len_and_iter(self) -> None:
        items = Classifications(
            classifications=(Classification("cat", 0.9), Classification("indoor", 0.7)),
        )
        assert isinstance(items, Label)
        assert items.kind == "classifications"
        assert len(items) == 2
        assert [item.label for item in items] == ["cat", "indoor"]

    def test_rejects_non_tuple(self) -> None:
        with pytest.raises(TypeError, match="must be a tuple"):
            Classifications(classifications=[Classification("cat")])  # type: ignore[arg-type]

    def test_rejects_non_classification_element(self) -> None:
        with pytest.raises(TypeError, match="Classification"):
            Classifications(classifications=("cat",))  # type: ignore[arg-type]


class TestSegmentation:
    def test_stores_copy_of_mapping_and_exposes_shape(self) -> None:
        source = {"pet": np.ones((4, 6), dtype=np.bool_)}
        seg = Segmentation(masks=source)
        source["extra"] = np.zeros((4, 6), dtype=np.bool_)
        assert isinstance(seg, Label)
        assert seg.kind == "segmentation"
        assert seg.shape == (4, 6)
        assert list(seg.masks) == ["pet"]

    def test_empty_segmentation_shape_is_none(self) -> None:
        assert Segmentation().shape is None

    def test_rejects_non_bool_mask(self) -> None:
        with pytest.raises(ValueError, match="2D bool ndarray"):
            Segmentation(masks={"pet": np.ones((4, 4), dtype=np.uint8)})

    def test_rejects_3d_mask(self) -> None:
        with pytest.raises(ValueError, match="2D bool ndarray"):
            Segmentation(masks={"pet": np.ones((1, 4, 4), dtype=np.bool_)})

    def test_rejects_empty_spatial_mask(self) -> None:
        with pytest.raises(ValueError, match="non-zero"):
            Segmentation(masks={"pet": np.zeros((0, 4), dtype=np.bool_)})

    def test_rejects_mismatched_shapes(self) -> None:
        with pytest.raises(ValueError, match="shape"):
            Segmentation(
                masks={
                    "pet": np.ones((4, 4), dtype=np.bool_),
                    "bg": np.ones((4, 5), dtype=np.bool_),
                }
            )

    def test_rejects_empty_class_name(self) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            Segmentation(masks={"": np.ones((2, 2), dtype=np.bool_)})

    def test_from_index_mask_sequence_and_ignore(self) -> None:
        index_map = np.array([[0, 1], [255, 1]], dtype=np.int64)
        seg = Segmentation.from_index_mask(
            index_map,
            classes=["bg", "pet", "border"],
            ignore_index=255,
        )
        assert set(seg.masks) == {"bg", "pet"}
        assert np.array_equal(seg.masks["bg"], np.array([[True, False], [False, False]]))
        assert np.array_equal(seg.masks["pet"], np.array([[False, True], [False, True]]))

    def test_from_index_mask_include_empty_and_mapping(self) -> None:
        index_map = np.array([[2, 2], [2, 2]], dtype=np.uint8)
        seg = Segmentation.from_index_mask(
            index_map,
            classes={1: "cat", 2: "dog"},
            include_empty=True,
        )
        assert set(seg.masks) == {"cat", "dog"}
        assert not seg.masks["cat"].any()
        assert seg.masks["dog"].all()

    def test_from_index_mask_rejects_float_array(self) -> None:
        with pytest.raises(ValueError, match="2D integer ndarray"):
            Segmentation.from_index_mask(np.zeros((2, 2), dtype=np.float32), ["bg"])

    def test_from_index_mask_rejects_duplicate_class_names(self) -> None:
        with pytest.raises(ValueError, match="Duplicate"):
            Segmentation.from_index_mask(np.zeros((2, 2), dtype=np.int32), ["dup", "dup"])
        with pytest.raises(ValueError, match="Duplicate"):
            Segmentation.from_index_mask(np.zeros((2, 2), dtype=np.int32), {0: "dup", 1: "dup"})


class TestRegression:
    def test_scalar_value(self) -> None:
        reg = Regression(value=3)
        assert isinstance(reg, Label)
        assert reg.kind == "regression"
        assert not reg.is_multi
        assert reg.value == 3.0
        assert isinstance(reg.value, float)
        assert reg.as_mapping() == {"value": 3.0}
        assert reg.as_mapping("age") == {"age": 3.0}

    def test_multi_output_value(self) -> None:
        reg = Regression(value={"x": 1, "y": 2.5})
        assert reg.is_multi
        assert reg.value == {"x": 1.0, "y": 2.5}
        assert reg.as_mapping() == {"x": 1.0, "y": 2.5}

    def test_rejects_empty_mapping(self) -> None:
        with pytest.raises(ValueError, match="must not be empty"):
            Regression(value={})

    def test_rejects_bool_and_non_finite(self) -> None:
        with pytest.raises(TypeError, match="finite real number"):
            Regression(value=False)
        with pytest.raises(ValueError, match="finite"):
            Regression(value=float("nan"))
        with pytest.raises(ValueError, match="finite"):
            Regression(value={"score": float("inf")})
