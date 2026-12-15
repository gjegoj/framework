"""Unit tests for dataset split strategies."""

from typing import Any

import numpy as np
import pandas as pd
import pytest

from mlfw.core import ConfigError, DataError
from mlfw.data.splits import ColumnSplit, GroupSplit, RandomSplit, StratifiedSplit, split_registry


def test_split_strategies_are_registered() -> None:
    for name, cls in [
        ("column", ColumnSplit),
        ("random", RandomSplit),
        ("stratified", StratifiedSplit),
        ("group", GroupSplit),
    ]:
        assert split_registry.get(name) is cls


def test_column_split_maps_labels_to_subsets() -> None:
    frame = pd.DataFrame({"fold": ["tr", "tr", "va", "te"], "val": [1, 2, 3, 4]})
    indices = ColumnSplit(column="fold", mapping={"tr": "train", "va": "val", "te": "test"}).split(frame)

    assert indices == {"train": [0, 1], "val": [2], "test": [3]}


@pytest.mark.parametrize(
    ("strategy", "kwargs"),
    [
        (RandomSplit, {"val_size": 0.2, "test_size": 0.2, "seed": 7}),
        (StratifiedSplit, {"column": "label", "val_size": 0.2, "test_size": 0.2, "seed": 7}),
    ],
)
def test_random_and_stratified_splits_cover_all_rows_disjointly(
    strategy: type[Any],
    kwargs: dict[str, Any],
) -> None:
    frame = pd.DataFrame({"label": ["a"] * 10 + ["b"] * 10})
    splits = strategy(**kwargs).split(frame)

    assert set(splits) == {"train", "val", "test"}
    combined = splits["train"] + splits["val"] + splits["test"]
    assert len(combined) == len(frame)
    assert set(combined) == set(range(len(frame)))


def test_stratified_split_preserves_class_ratios() -> None:
    frame = pd.DataFrame({"label": ["a"] * 20 + ["b"] * 10})
    splits = StratifiedSplit(column="label", val_size=0.2, seed=42).split(frame)

    val_labels = frame.iloc[splits["val"]]["label"].value_counts().to_dict()
    assert val_labels == {"a": 4, "b": 2}


def test_stratified_split_supports_quantile_bins_for_continuous_targets() -> None:
    frame = pd.DataFrame({"target": np.linspace(0.0, 100.0, 40)})
    splits = StratifiedSplit(column="target", val_size=0.25, test_size=0.25, seed=7, bins=4).split(frame)

    assert set(splits) == {"train", "val", "test"}
    combined = splits["train"] + splits["val"] + splits["test"]
    assert sorted(combined) == list(range(40))
    # Each quartile (10 values) should contribute roughly equally across splits.
    assert abs(frame.iloc[splits["train"]]["target"].mean() - 50.0) < 10.0
    assert abs(frame.iloc[splits["val"]]["target"].mean() - 50.0) < 15.0


def test_group_split_never_shares_groups_between_subsets() -> None:
    groups = [f"patient_{g}" for g in range(10) for _ in range(3)]
    frame = pd.DataFrame({"patient_id": groups})
    splits = GroupSplit(column="patient_id", val_size=0.2, test_size=0.2, seed=11).split(frame)

    train_groups = set(frame.iloc[splits["train"]]["patient_id"])
    val_groups = set(frame.iloc[splits["val"]]["patient_id"])
    test_groups = set(frame.iloc[splits["test"]]["patient_id"])

    assert train_groups.isdisjoint(val_groups)
    assert train_groups.isdisjoint(test_groups)
    assert val_groups.isdisjoint(test_groups)
    assert sorted(splits["train"] + splits["val"] + splits["test"]) == list(range(len(frame)))


def test_group_split_preserves_numeric_order_and_normalizes_mixed_keys() -> None:
    split = GroupSplit("person", val_size=0.25, seed=42)
    assert split.split(pd.DataFrame({"person": [10, 2, 3, 14]})) == {"train": [0, 1, 3], "val": [2]}
    assert split.split(pd.DataFrame({"person": [1, 2, "1 ", "bob"]})) == {"train": [1, 3], "val": [0, 2]}


@pytest.mark.parametrize(
    ("val_size", "test_size", "seed"),
    [
        (0.0, 0.0, 42),
        (1.0, 0.0, 42),
        (-0.1, 0.2, 42),
        (0.5, -0.1, 42),
        (0.6, 0.4, 42),
        (0.7, 0.5, 42),
        (0.2, False, 42),
        (True, 0.0, 42),
        (0.2, 0.0, True),
    ],
)
def test_ratio_splits_reject_invalid_init_params(val_size: Any, test_size: Any, seed: Any) -> None:
    with pytest.raises(ConfigError, match="Split"):
        RandomSplit(val_size=val_size, test_size=test_size, seed=seed)


@pytest.mark.parametrize(
    ("factory", "msg_fragment"),
    [
        (lambda: ColumnSplit(column=""), "column"),
        (lambda: ColumnSplit(column="   "), "column"),
        (lambda: ColumnSplit(mapping={"": "train"}), "mapping"),
        (lambda: ColumnSplit(mapping={"tr": "unknown"}), "stage"),
        (lambda: StratifiedSplit(column=""), "column"),
        (lambda: StratifiedSplit(column="y", bins=1), "bins"),
        (lambda: StratifiedSplit(column="y", bins=True), "bins"),
        (lambda: GroupSplit(column="   "), "column"),
    ],
)
def test_split_strategies_reject_invalid_constructor_args(factory: Any, msg_fragment: str) -> None:
    with pytest.raises(ConfigError, match=msg_fragment):
        factory()


@pytest.mark.parametrize(
    ("splitter", "frame", "expected_exc", "msg_fragment"),
    [
        (RandomSplit(), pd.DataFrame({"a": []}), DataError, "empty"),
        (ColumnSplit(column="missing"), pd.DataFrame({"a": [1, 2]}), ConfigError, "not found"),
        (ColumnSplit(column="split"), pd.DataFrame({"split": ["val", "test"]}), DataError, "no 'train' rows"),
        (ColumnSplit(column="split"), pd.DataFrame({"split": ["train", "   "]}), DataError, "empty"),
        (ColumnSplit(column="split"), pd.DataFrame({"split": ["train", "valid"]}), DataError, "Unknown split"),
        (StratifiedSplit(column="y"), pd.DataFrame({"y": ["a", None, "b", "b"]}), DataError, "missing values"),
        (GroupSplit(column="g"), pd.DataFrame({"g": ["g1", "g1", "g1"]}), DataError, "GroupSplit failed"),
        (GroupSplit(column="g"), pd.DataFrame({"g": ["g1", "  ", "g2"]}), DataError, "empty.*'g'"),
        (StratifiedSplit(column="y"), pd.DataFrame({"y": ["a", "a", "b"]}), DataError, "column 'y'"),
        (
            StratifiedSplit(column="y", bins=4),
            pd.DataFrame({"y": ["a", "a", "b", "b"]}),
            DataError,
            "numeric",
        ),
        (
            StratifiedSplit(column="y", bins=4),
            pd.DataFrame({"y": [1.0] * 10}),
            DataError,
            "quantile bins",
        ),
    ],
)
def test_split_strategies_reject_invalid_frames(
    splitter: Any,
    frame: pd.DataFrame,
    expected_exc: type[Exception],
    msg_fragment: str,
) -> None:
    with pytest.raises(expected_exc, match=msg_fragment):
        splitter.split(frame)
