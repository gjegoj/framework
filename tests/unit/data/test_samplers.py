"""Unit tests for TrainSampler strategies."""

import pandas as pd
import pytest

from mlfw.core import ConfigError, DataError
from mlfw.data.encoders import ContinuousEncoder, LabelEncoder
from mlfw.data.samplers import WeightedClassSampler, sampler_registry


def test_weighted_class_sampler_is_registered_and_assigns_inverse_frequency_weights() -> None:
    assert sampler_registry.get("weighted") is WeightedClassSampler

    train_df = pd.DataFrame({"y": ["major", "major", "major", "major", "minor", "minor"]})
    encoder = LabelEncoder(name="y", column="y")
    encoder.fit(train_df)

    torch_sampler = WeightedClassSampler(target="y").build(train_df, {"y": encoder})
    assert list(torch_sampler.weights.tolist()) == pytest.approx([0.25, 0.25, 0.25, 0.25, 0.5, 0.5])


def test_weighted_class_sampler_rejects_oversubscription_without_replacement() -> None:
    train_df = pd.DataFrame({"y": ["a", "b"]})
    encoder = LabelEncoder(name="y", column="y")
    encoder.fit(train_df)

    with pytest.raises(ConfigError, match="without replacement"):
        WeightedClassSampler(target="y", num_samples=3, replacement=False).build(train_df, {"y": encoder})


def test_weighted_class_sampler_rejects_invalid_target_and_missing_labels() -> None:
    with pytest.raises(ConfigError, match="num_samples"):
        WeightedClassSampler(target="y", num_samples=0)

    train_df = pd.DataFrame({"y": ["a", None], "score": [1.0, 2.0]})
    cont = ContinuousEncoder(name="score", column="score")
    cont.fit(train_df)
    lbl = LabelEncoder(name="y", column="y")
    lbl.fit(train_df)

    with pytest.raises(ConfigError, match="not found"):
        WeightedClassSampler(target="missing").build(train_df, {"y": lbl})

    with pytest.raises(ConfigError, match="ClassIndexedTarget"):
        WeightedClassSampler(target="score").build(train_df, {"score": cont})

    with pytest.raises(DataError, match="missing label"):
        WeightedClassSampler(target="y").build(train_df, {"y": lbl})
