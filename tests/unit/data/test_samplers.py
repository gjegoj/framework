"""Unit tests for TrainSampler strategies."""

from typing import Any

import pandas as pd
import pytest

from mlfw.core import ConfigError, DataError
from mlfw.data.samplers import WeightedClassSampler, sampler_registry


def test_weighted_class_sampler_is_registered_and_assigns_inverse_frequency_weights() -> None:
    assert sampler_registry.get("weighted") is WeightedClassSampler

    train_df = pd.DataFrame({"species": ["major", "major", "major", "major", "minor", "minor"]})
    torch_sampler = WeightedClassSampler(column="species").build(train_df)
    assert list(torch_sampler.weights.tolist()) == pytest.approx([0.25, 0.25, 0.25, 0.25, 0.5, 0.5])

    sqrt_sampler = WeightedClassSampler(column="species", power=0.5).build(train_df)
    assert list(sqrt_sampler.weights.tolist()) == pytest.approx([0.5, 0.5, 0.5, 0.5, 2**-0.5, 2**-0.5])


def test_weighted_class_sampler_rejects_oversubscription_without_replacement() -> None:
    train_df = pd.DataFrame({"y": ["a", "b"]})
    with pytest.raises(ConfigError, match="without replacement"):
        WeightedClassSampler(column="y", num_samples=3, replacement=False).build(train_df)


@pytest.mark.parametrize(
    ("kwargs", "msg_fragment"),
    [
        ({"column": ""}, "column"),
        ({"column": "   "}, "column"),
        ({"column": "y", "num_samples": 0}, "num_samples"),
        ({"column": "y", "num_samples": -3}, "num_samples"),
        ({"column": "y", "num_samples": True}, "num_samples"),
        ({"column": "y", "power": 0.0}, "power"),
        ({"column": "y", "power": -0.5}, "power"),
        ({"column": "y", "power": 1.5}, "power"),
        ({"column": "y", "power": float("nan")}, "power"),
        ({"column": "y", "power": True}, "power"),
    ],
)
def test_weighted_class_sampler_rejects_invalid_init_params(
    kwargs: dict[str, Any],
    msg_fragment: str,
) -> None:
    with pytest.raises(ConfigError, match=msg_fragment):
        WeightedClassSampler(**kwargs)


def test_weighted_class_sampler_rejects_empty_missing_column_and_missing_values() -> None:
    with pytest.raises(DataError, match="empty"):
        WeightedClassSampler(column="y").build(pd.DataFrame({"y": []}))

    train_df = pd.DataFrame({"y": ["a", None]})
    with pytest.raises(ConfigError, match="not found"):
        WeightedClassSampler(column="missing").build(train_df)

    with pytest.raises(DataError, match="missing values"):
        WeightedClassSampler(column="y").build(train_df)
