"""Unit tests for LabelEncoder (closed-set classification and open-set identities)."""

import pandas as pd
import pytest

from mlfw.core import ConfigError, DataError, Geometry
from mlfw.data.encoders import ClassIndexedTarget, LabelEncoder


def test_label_encoder_fits_sorted_classes_and_maps_missing_to_ignore_index() -> None:
    train_df = pd.DataFrame({"species": ["zebra", "cat", "dog", None]})
    encoder = LabelEncoder(name="species", column="species", ignore_index=-100)
    info = encoder.fit(train_df)

    assert isinstance(encoder, ClassIndexedTarget)
    assert info.class_names == ("cat", "dog", "zebra")
    assert info.num_classes == 3
    assert info.ignore_index == -100
    assert info.geometry is Geometry.NONE
    assert info.open_set is False

    assert encoder.encode(encoder.load({"species": "cat"})).item() == 0
    assert encoder.encode(encoder.load({"species": "zebra"})).item() == 2
    assert encoder.encode(encoder.load({"species": None})).item() == -100


def test_label_encoder_class_indices_returns_fast_index_list() -> None:
    train_df = pd.DataFrame({"species": ["dog", "cat", "dog"]})
    encoder = LabelEncoder(name="species", column="species")
    encoder.fit(train_df)
    assert encoder.class_indices(train_df) == [1, 0, 1]


def test_label_encoder_open_set_interns_eval_identities_without_mutating_target_info() -> None:
    train_df = pd.DataFrame({"person": ["alice", "bob"]})
    val_df = pd.DataFrame({"person": ["charlie", "alice", "dana"]})

    encoder = LabelEncoder(name="person", column="person", open_set=True)
    info = encoder.fit(train_df)
    assert info.open_set is True
    assert info.class_names == ("alice", "bob")
    assert info.num_classes == 2

    encoder.prepare_split(val_df)
    # Learned classes keep 0..1; sorted unseen eval labels receive 2, 3
    assert encoder.encode(encoder.load({"person": "alice"})).item() == 0
    assert encoder.encode(encoder.load({"person": "charlie"})).item() == 2
    assert encoder.encode(encoder.load({"person": "dana"})).item() == 3
    # Unseen eval identities stay excluded from TargetInfo.class_names
    assert info.num_classes == 2


def test_label_encoder_refuses_invalid_vocabularies_and_unseen_closed_set_labels() -> None:
    with pytest.raises(ConfigError, match="empty"):
        LabelEncoder(name="y", column="y", classes=[])

    with pytest.raises(ConfigError, match="duplicates"):
        LabelEncoder(name="y", column="y", classes=["a", "a"])

    encoder = LabelEncoder(name="y", column="y")
    encoder.fit(pd.DataFrame({"y": ["a", "b"]}))
    with pytest.raises(DataError, match="unknown class"):
        encoder.encode(encoder.load({"y": "unseen"}))


def test_label_encoder_open_set_still_refuses_unprepared_eval_labels() -> None:
    encoder = LabelEncoder(name="y", column="y", open_set=True)
    encoder.fit(pd.DataFrame({"y": ["a", "b"]}))
    with pytest.raises(DataError, match="unknown class"):
        encoder.encode(encoder.load({"y": "never_prepared"}))
