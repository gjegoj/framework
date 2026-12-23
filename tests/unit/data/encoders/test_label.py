"""Unit tests for closed-set LabelEncoder and vocabulary resolution."""

from pathlib import Path

import pandas as pd
import pytest

from mlfw.core import ConfigError, DataError, Geometry
from mlfw.data import LabelEncoder, TableSource


def test_label_encoder_uses_only_declared_names_from_list_mapping_or_file(tmp_path: Path) -> None:
    classes_file = tmp_path / "classes.txt"
    classes_file.write_text("cat\n\ndog\nzebra\n", encoding="utf-8")

    by_list = LabelEncoder(name="species", column="species", classes=["cat", "dog", "zebra"])
    by_mapping = LabelEncoder(name="species", column="species", classes={0: "cat", 1: "dog", 2: "zebra"})
    by_file = LabelEncoder(name="species", column="species", classes=classes_file)

    train_df = pd.DataFrame({"species": [" zebra ", "cat", "dog"]})
    for encoder in (by_list, by_mapping, by_file):
        info = encoder.fit(train_df)
        assert info.classes == ("cat", "dog", "zebra")
        assert encoder.classes == ("cat", "dog", "zebra")
        assert info.num_classes == 3
        assert info.ignore_index is None
        assert info.geometry is Geometry.NONE
        assert info.open_set is False
        assert encoder.encode(encoder.load({"species": "cat"})).item() == 0
        assert encoder.encode(encoder.load({"species": "dog"})).item() == 1
        assert encoder.encode(encoder.load({"species": " zebra "})).item() == 2
        with pytest.raises(DataError, match=r"unknown class.*'1'"):
            encoder.validate(pd.DataFrame({"species": [1]}))
        with pytest.raises(DataError, match=r"unknown class.*'0'"):
            encoder.encode("0")


@pytest.mark.parametrize("ignore_index", [-100, 2])
def test_missing_label_uses_an_index_outside_the_vocabulary(ignore_index: int) -> None:
    with_ignore = LabelEncoder(name="species", column="species", classes=["cat", "dog"], ignore_index=ignore_index)
    ignore_info = with_ignore.fit(pd.DataFrame({"species": ["cat", None]}))
    assert ignore_info.ignore_index == ignore_index
    assert with_ignore.encode(with_ignore.load({"species": None})).item() == ignore_index


@pytest.mark.parametrize(("index", "name"), [(0, "cat"), (1, "dog")])
def test_ignore_index_cannot_hide_a_class(index: int, name: str) -> None:
    with pytest.raises(ConfigError, match=rf"species.*ignore_index.*{index}.*{name}"):
        LabelEncoder("species", "label", classes=["cat", "dog"], ignore_index=index)


def test_numeric_labels_follow_declared_order_and_reject_undeclared_ties() -> None:
    encoder = LabelEncoder("y", "label", classes=["1", "0"])
    assert encoder.encode(1).item() == 0
    assert encoder.encode(0.0).item() == 1

    preference = LabelEncoder("winner", "label", classes=["-1", "1"])
    assert preference.encode(-1).item() == 0
    assert preference.encode(1).item() == 1
    with pytest.raises(DataError, match=r"unknown class.*'0'"):
        preference.fit(pd.DataFrame({"label": [-1, 0, 1]}))


def test_signed_class_names_require_the_sign_to_survive_csv_parsing(tmp_path: Path) -> None:
    path = tmp_path / "pairs.csv"
    path.write_text("label\n+1\n-1\n")
    encoder = LabelEncoder("winner", "label", classes=["+1", "-1"])
    inferred = TableSource(path).load()
    assert isinstance(inferred, pd.DataFrame)
    with pytest.raises(DataError, match=r"unknown class.*'1'"):
        encoder.fit(inferred)
    frame = TableSource(path, dtype={"label": "string"}).load()
    assert isinstance(frame, pd.DataFrame)
    encoder.fit(frame)
    assert [encoder.encode(value).item() for value in frame["label"]] == [0, 1]


def test_label_encoder_validates_train_and_eval_splits_upfront() -> None:
    encoder = LabelEncoder(name="y", column="y", classes=["cat", "dog"])
    with pytest.raises(DataError, match="unknown class"):
        encoder.fit(pd.DataFrame({"y": ["cat", "fox"]}))

    encoder.fit(pd.DataFrame({"y": ["cat", "dog"]}))
    with pytest.raises(DataError, match="unknown class"):
        encoder.validate(pd.DataFrame({"y": ["fox"]}))

    with pytest.raises(DataError, match=r"missing label.*ignore_index"):
        encoder.fit(pd.DataFrame({"y": ["cat", None]}))


def test_label_encoder_refuses_invalid_vocabularies_and_files(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="empty"):
        LabelEncoder(name="y", column="y", classes=[])
    with pytest.raises(ConfigError, match="duplicates"):
        LabelEncoder(name="y", column="y", classes=["a", "a"])
    with pytest.raises(ConfigError, match="contiguous"):
        LabelEncoder(name="y", column="y", classes={1: "a", 2: "b"})
    with pytest.raises(DataError, match="class file"):
        LabelEncoder(name="y", column="y", classes=tmp_path / "missing.txt")


def test_years_are_class_names() -> None:
    years = LabelEncoder(name="year", column="year", classes=["2020", "2021"])
    assert years.encode(years.load({"year": "2020"})).item() == 0
    assert years.encode(years.load({"year": "2021"})).item() == 1


def test_schema_only_target_encoders_describe_without_reading_table() -> None:
    from mlfw.core import Geometry, TargetInfo
    from mlfw.data.encoders import ContinuousEncoder, MaskEncoder, MultilabelEncoder

    frame = pd.DataFrame({"other": [1, 2]})

    label = LabelEncoder(name="old_cls", column=None, classes=["a", "b", "c"], ignore_index=-100)
    assert label.has_column is False
    assert label.describe() == TargetInfo(name="old_cls", classes=("a", "b", "c"), has_target=False)

    mask = MaskEncoder(name="old_seg", column=None, classes=["bg", "fg"], ignore_index=255)
    assert mask.has_column is False
    assert mask.describe() == TargetInfo(name="old_seg", classes=("bg", "fg"), geometry=Geometry.MASK, has_target=False)

    multilabel = MultilabelEncoder(name="old_ml", column=None, classes=["x", "y"])
    assert multilabel.has_column is False
    assert multilabel.describe() == TargetInfo(name="old_ml", classes=("x", "y"), num_outputs=2, has_target=False)
    with pytest.raises(ConfigError, match="explicit 'classes' is required when column is None"):
        MultilabelEncoder(name="old_ml", column=None)

    continuous = ContinuousEncoder(name="old_reg", column=None, value_range=(0.0, 10.0), num_outputs=3)
    assert continuous.has_column is False
    assert continuous.describe() == TargetInfo(name="old_reg", num_outputs=3, value_range=(0.0, 10.0), has_target=False)
    assert ContinuousEncoder(name="old_scalar", column=None).describe() == TargetInfo(
        name="old_scalar", num_outputs=1, has_target=False
    )
    with pytest.raises(ConfigError, match="num_outputs"):
        ContinuousEncoder(name="bad_reg", column=None, num_outputs=0)
    with pytest.raises(ConfigError, match="does not match"):
        ContinuousEncoder(name="bad_reg", column="y", num_outputs=2)

    for encoder in (label, mask, multilabel, continuous):
        with pytest.raises(ConfigError, match="column is None"):
            encoder.fit(frame)
        with pytest.raises(ConfigError, match="column is None"):
            encoder.validate(frame)
        with pytest.raises(ConfigError, match="column is None"):
            encoder.load({"other": 1})
        with pytest.raises(ConfigError, match="column is None"):
            encoder.encode(0)

    # Omitting column altogether must fail constructor/schema validation rather than defaulting to None.
    with pytest.raises(TypeError, match="column"):
        LabelEncoder(name="missing", classes=["a", "b"])  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="column"):
        MaskEncoder(name="missing", classes=["bg", "fg"])  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="column"):
        MultilabelEncoder(name="missing", classes=["x", "y"])  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="column"):
        ContinuousEncoder(name="missing")  # type: ignore[call-arg]
