"""Unit tests for MultilabelEncoder."""

from pathlib import Path

import pandas as pd
import pytest
import torch

from mlfw.core import ConfigError, DataError, Geometry
from mlfw.data.encoders import MultilabelEncoder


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
