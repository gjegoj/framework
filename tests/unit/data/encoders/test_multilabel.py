"""Unit tests for MultilabelEncoder."""

from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import torch

from mlfw.core import ConfigError, DataError, Geometry
from mlfw.data import MultilabelEncoder, TableSource


def test_multilabel_encoder_handles_delimited_column_with_explicit_classes(tmp_path: Path) -> None:
    classes_file = tmp_path / "tags.txt"
    classes_file.write_text("cat\ndog\noutdoors\n", encoding="utf-8")

    df = pd.DataFrame({"tags": ["cat, outdoors", "", "dog"]})
    encoder = MultilabelEncoder(name="tags", column="tags", classes=classes_file)
    info = encoder.fit(df)

    assert info.geometry is Geometry.NONE
    assert info.num_classes == 3
    assert info.num_outputs == 3
    assert info.classes == ("cat", "dog", "outdoors")
    assert encoder.classes == ("cat", "dog", "outdoors")
    assert torch.equal(encoder.encode(encoder.load({"tags": "dog,cat"})), torch.tensor([1.0, 1.0, 0.0]))
    assert torch.equal(encoder.encode(encoder.load({"tags": ""})), torch.tensor([0.0, 0.0, 0.0]))


def test_multilabel_encoder_handles_indicator_columns() -> None:
    df = pd.DataFrame({"indoor": [1, 0], "night": [0, 1]})
    encoder = MultilabelEncoder(name="attrs", column=["indoor", "night"])
    info = encoder.fit(df)

    assert info.classes == ("indoor", "night")
    assert encoder.classes == ("indoor", "night")
    assert torch.equal(encoder.encode(encoder.load({"indoor": 0, "night": 1})), torch.tensor([0.0, 1.0]))


@pytest.mark.parametrize("cell", [None, float("nan"), pd.NA, ["cat", None]])
def test_missing_annotations_are_rejected_during_validation_and_loading(cell: object) -> None:
    encoder = MultilabelEncoder("attributes", "tags", classes=["cat", "None"])
    with pytest.raises(DataError, match=r"attributes.*missing.*tags"):
        encoder.validate(pd.DataFrame({"tags": [cell]}))
    with pytest.raises(DataError, match=r"attributes.*missing.*tags"):
        encoder.load({"tags": cell})


def test_empty_tag_sets_are_distinct_from_missing_annotations(tmp_path: Path) -> None:
    csv = tmp_path / "tags.csv"
    csv.write_text("id,tags\n1,\n2,NA\n")
    jsonl = tmp_path / "tags.jsonl"
    jsonl.write_text('{"tags": []}\n{"tags": null}\n')
    encoder = MultilabelEncoder("attributes", "tags", classes=["cat", "dog"])
    for source in (TableSource(csv, keep_default_na=False, na_values={"tags": ["NA"]}), TableSource(jsonl)):
        frame = source.load()
        assert isinstance(frame, pd.DataFrame)
        encoder.fit(frame.iloc[:1])
        assert encoder.encode(encoder.load(frame.iloc[0].to_dict())).tolist() == [0.0, 0.0]
        with pytest.raises(DataError, match=r"missing.*tags"):
            encoder.validate(frame.iloc[1:])


def test_python_csv_reader_distinguishes_empty_tags_from_an_omitted_final_field(tmp_path: Path) -> None:
    csv = tmp_path / "tags.csv"
    csv.write_text("id,tags\n1,\n2\n")
    frame = TableSource(csv, engine="python", keep_default_na=False).load()
    assert isinstance(frame, pd.DataFrame)
    encoder = MultilabelEncoder("attributes", "tags", classes=["cat", "dog"])
    assert encoder.encode(encoder.load(frame.iloc[0].to_dict())).tolist() == [0.0, 0.0]
    with pytest.raises(DataError, match=r"missing.*tags"):
        encoder.validate(frame.iloc[1:])


def test_multilabel_uses_declared_names_for_strings_lists_and_numeric_cells() -> None:
    encoder = MultilabelEncoder("attrs", "tags", classes=["cat", "dog"])
    with pytest.raises(DataError, match=r"unknown class.*'1'"):
        encoder.fit(pd.DataFrame({"tags": ["cat,1"]}))
    with pytest.raises(DataError, match=r"unknown class.*'0'"):
        encoder.encode(encoder.load({"tags": [0]}))

    numeric = MultilabelEncoder("attrs", "tags", classes=["1", "2"])
    numeric.fit(pd.DataFrame({"tags": [1.0, [2.0], "1,2"]}))
    assert numeric.encode(numeric.load({"tags": 1.0})).tolist() == [1.0, 0.0]
    assert numeric.encode(numeric.load({"tags": [2.0]})).tolist() == [0.0, 1.0]


def test_indicator_columns_follow_the_declared_order() -> None:
    unordered: Any = {"night", "indoor"}
    with pytest.raises(ConfigError, match="ordered"):
        MultilabelEncoder("attrs", unordered, classes=["dark", "inside"])
    encoder = MultilabelEncoder("attrs", ["night", "indoor"], classes=["dark", "inside"])
    assert encoder.encode(encoder.load({"indoor": 0, "night": 1})).tolist() == [1.0, 0.0]


def test_multilabel_encoder_rejects_missing_or_duplicate_classes() -> None:
    with pytest.raises(ConfigError, match="explicit 'classes' is required"):
        MultilabelEncoder(name="tags", column="tags")
    with pytest.raises(ConfigError, match="duplicate"):
        MultilabelEncoder(name="tags", column="tags", classes=["cat", "cat"])
    with pytest.raises(ConfigError, match="duplicate"):
        MultilabelEncoder(name="tags", column=["cat", "cat"])
    with pytest.raises(ConfigError, match="delimiter"):
        MultilabelEncoder(name="tags", column="tags", classes=["cat"], delimiter="")


def test_multilabel_encoder_validates_unknown_tags_upfront() -> None:
    encoder = MultilabelEncoder(name="tags", column="tags", classes=["cat"])
    encoder.fit(pd.DataFrame({"tags": ["cat"]}))
    with pytest.raises(DataError, match="unknown class"):
        encoder.validate(pd.DataFrame({"tags": ["dog"]}))
    with pytest.raises(DataError, match="unknown class"):
        encoder.encode(encoder.load({"tags": "dog"}))


@pytest.mark.parametrize("bad_indicator", [-1, 2, 0.5, float("nan"), None])
def test_multilabel_encoder_rejects_non_binary_indicator_values(bad_indicator: object) -> None:
    encoder = MultilabelEncoder(name="attrs", column=["indoor", "night"])
    with pytest.raises(DataError):
        encoder.fit(pd.DataFrame({"indoor": [bad_indicator], "night": [0]}))
    with pytest.raises(DataError):
        encoder.load({"indoor": bad_indicator, "night": 0})
