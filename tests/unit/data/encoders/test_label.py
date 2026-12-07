"""Unit tests for closed-set LabelEncoder and vocabulary resolution."""

from pathlib import Path

import pandas as pd
import pytest

from mlfw.core import ConfigError, DataError, Geometry
from mlfw.data.encoders import LabelEncoder


def test_label_encoder_supports_list_mapping_file_and_index_cells(tmp_path: Path) -> None:
    classes_file = tmp_path / "classes.txt"
    classes_file.write_text("cat\n\ndog\nzebra\n", encoding="utf-8")

    by_list = LabelEncoder(name="species", column="species", classes=["cat", "dog", "zebra"])
    by_mapping = LabelEncoder(name="species", column="species", classes={0: "cat", 1: "dog", 2: "zebra"})
    by_file = LabelEncoder(name="species", column="species", classes=classes_file)

    train_df = pd.DataFrame({"species": [" zebra ", "cat", 1]})
    for encoder in (by_list, by_mapping, by_file):
        info = encoder.fit(train_df)
        assert info.classes == ("cat", "dog", "zebra")
        assert encoder.classes == ("cat", "dog", "zebra")
        assert info.num_classes == 3
        assert info.ignore_index is None
        assert info.geometry is Geometry.NONE
        assert info.open_set is False
        assert encoder.encode(encoder.load({"species": "cat"})).item() == 0
        assert encoder.encode(encoder.load({"species": 1})).item() == 1
        assert encoder.encode(encoder.load({"species": 2.0})).item() == 2

    with_ignore = LabelEncoder(name="species", column="species", classes=["cat", "dog", "zebra"], ignore_index=-100)
    ignore_info = with_ignore.fit(pd.DataFrame({"species": ["cat", None]}))
    assert ignore_info.ignore_index == -100
    assert with_ignore.encode(with_ignore.load({"species": None})).item() == -100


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
    with pytest.raises(ConfigError, match="spell another class"):
        LabelEncoder(name="y", column="y", classes=["1", "0"])
    with pytest.raises(DataError, match="class file"):
        LabelEncoder(name="y", column="y", classes=tmp_path / "missing.txt")

    # Numeric class names outside 0..N-1 do not collide with any class index.
    years = LabelEncoder(name="year", column="year", classes=["2020", "2021"])
    assert years.encode(years.load({"year": "2020"})).item() == 0
    assert years.encode(years.load({"year": "2021"})).item() == 1
