"""Unit tests for MultilabelEncoder."""

import pandas as pd
import pytest
import torch

from mlfw.core import ConfigError, DataError, Geometry
from mlfw.data.encoders import MultilabelEncoder


def test_multilabel_encoder_handles_delimited_column() -> None:
    df = pd.DataFrame({"tags": ["cat, outdoors", "", "dog"]})
    encoder = MultilabelEncoder(name="tags", column="tags")
    info = encoder.fit(df)

    assert info.geometry is Geometry.NONE
    assert info.num_classes == 3
    assert info.num_outputs == 3
    assert info.class_names == ("cat", "dog", "outdoors")
    assert torch.equal(encoder.encode(encoder.load({"tags": "dog,cat"})), torch.tensor([1.0, 1.0, 0.0]))
    assert torch.equal(encoder.encode(encoder.load({"tags": ""})), torch.tensor([0.0, 0.0, 0.0]))


def test_multilabel_encoder_handles_indicator_columns() -> None:
    df = pd.DataFrame({"indoor": [1, 0], "night": [0, 1]})
    encoder = MultilabelEncoder(name="attrs", column=["indoor", "night"])
    info = encoder.fit(df)

    assert info.class_names == ("indoor", "night")
    assert torch.equal(encoder.encode(encoder.load({"indoor": 0, "night": 1})), torch.tensor([0.0, 1.0]))


def test_multilabel_encoder_rejects_duplicate_classes() -> None:
    with pytest.raises(ConfigError, match="duplicate"):
        MultilabelEncoder(name="tags", column="tags", classes=["cat", "cat"])
    with pytest.raises(ConfigError, match="duplicate"):
        MultilabelEncoder(name="tags", column=["cat", "cat"])


def test_multilabel_encoder_refuses_invalid_config_and_unseen_tags() -> None:
    with pytest.raises(ConfigError, match="delimiter"):
        MultilabelEncoder(name="tags", column="tags", delimiter="")

    encoder = MultilabelEncoder(name="tags", column="tags")
    encoder.fit(pd.DataFrame({"tags": ["cat"]}))
    with pytest.raises(DataError, match="unknown label"):
        encoder.encode(encoder.load({"tags": "dog"}))
