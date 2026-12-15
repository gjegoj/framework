"""Unit tests for ContinuousEncoder."""

from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from mlfw.core import ConfigError, DataError, Geometry, Sample
from mlfw.data.dataset import TableDataset
from mlfw.data.encoders import ContinuousEncoder, RawEncoder


def test_continuous_encoder_encodes_scalar_and_multi_output() -> None:
    df = pd.DataFrame({"age": [12.5], "x": [1.0], "y": [2.5]})

    scalar_enc = ContinuousEncoder(name="age", column="age")
    scalar_info = scalar_enc.fit(df)
    assert scalar_info.num_outputs == 1
    assert scalar_info.geometry is Geometry.NONE
    scalar = scalar_enc.encode(scalar_enc.load({"age": "12.5"}))
    assert scalar.shape == ()
    assert scalar.item() == pytest.approx(12.5)

    vec_enc = ContinuousEncoder(name="coords", column=["x", "y"])
    assert vec_enc.fit(df).num_outputs == 2
    vec = vec_enc.encode(vec_enc.load({"x": 1.0, "y": 2.5}))
    assert vec.shape == (2,)
    assert vec.tolist() == pytest.approx([1.0, 2.5])


@pytest.mark.parametrize("bad_value", ["not_a_number", float("inf"), 1e40, None, True])
def test_continuous_encoder_rejects_invalid_values_on_validate_and_load(bad_value: object) -> None:
    encoder = ContinuousEncoder(name="age", column="age")
    encoder.fit(pd.DataFrame({"age": [1.0]}))
    with pytest.raises(DataError):
        encoder.validate(pd.DataFrame({"age": [bad_value]}))
    with pytest.raises(DataError):
        encoder.load({"age": bad_value})


@pytest.mark.parametrize("column", [{"yaw", "pitch"}, {"yaw": 0, "pitch": 1}])
def test_continuous_columns_require_an_ordered_sequence(column: Any) -> None:
    with pytest.raises(ConfigError, match="ordered"):
        ContinuousEncoder("pose", column)


def test_continuous_encoder_rejects_empty_column_sequence() -> None:
    with pytest.raises(ConfigError, match="empty"):
        ContinuousEncoder(name="coords", column=[])


def test_continuous_encoder_emits_and_enforces_value_range() -> None:
    df = pd.DataFrame({"age": [0.0, 42.5, 100.0], "yaw": [-90.0, 0.0, 90.0], "pitch": [-45.0, 10.0, 90.0]})

    scalar_enc = ContinuousEncoder(name="age", column="age", value_range=[0.0, 100.0])
    assert scalar_enc.value_range == (0.0, 100.0)
    scalar_info = scalar_enc.fit(df)
    assert scalar_info.value_range == (0.0, 100.0)
    assert scalar_enc.encode(0.0).item() == pytest.approx(0.0)
    assert scalar_enc.encode(np.array(42.5)).item() == pytest.approx(42.5)
    assert scalar_enc.encode(torch.tensor(100.0)).item() == pytest.approx(100.0)

    multi_enc = ContinuousEncoder(name="pose", column=["yaw", "pitch"], value_range=(-90.0, 90.0))
    assert multi_enc.fit(df).value_range == (-90.0, 90.0)
    for variant in ([-90.0, 90.0], np.array([-90.0, 90.0]), torch.tensor([-90.0, 90.0])):
        encoded = multi_enc.encode(variant)
        assert encoded.dtype is torch.float32
        assert encoded.shape == (2,)
        assert encoded.tolist() == pytest.approx([-90.0, 90.0])

    # Float32 endpoint consistency across float64 and float32 inputs.
    endpoint_enc = ContinuousEncoder(name="ratio", column="ratio", value_range=[0.0, 0.3])
    endpoint_enc.fit(pd.DataFrame({"ratio": pd.Series([0.0, 0.3], dtype="float32")}))
    endpoint_enc.validate(pd.DataFrame({"ratio": [0.3]}))
    assert endpoint_enc.encode(np.float32(0.3)).item() == pytest.approx(0.3)
    just_past = float(np.nextafter(np.float32(0.3), np.float32(1.0)))
    with pytest.raises(DataError, match="outside"):
        endpoint_enc.encode(just_past)
    with pytest.raises(DataError, match="outside"):
        endpoint_enc.validate(pd.DataFrame({"ratio": [just_past]}))

    for bad_scalar in (torch.tensor([1.0]), np.array([True])):
        with pytest.raises(DataError):
            scalar_enc.encode(bad_scalar)
    for bad_vec in (torch.zeros(2, 1), torch.tensor([True, False])):
        with pytest.raises(DataError):
            multi_enc.encode(bad_vec)


def test_continuous_encoder_validate_rejects_out_of_range_values() -> None:
    encoder = ContinuousEncoder(name="age", column="age", value_range=[0.0, 100.0])
    encoder.fit(pd.DataFrame({"age": [10.0, 50.0]}))

    with pytest.raises(DataError, match=r"age.*outside.*\[0\.0, 100\.0\]"):
        encoder.validate(pd.DataFrame({"age": [10.0, -1.0, 105.0]}))


def test_continuous_encoder_encode_rejects_out_of_range_after_sample_transform() -> None:
    encoder = ContinuousEncoder(name="age", column="age", value_range=[0.0, 100.0])
    frame = pd.DataFrame({"id": [1], "age": [90.0]})
    encoder.fit(frame)

    def _shift_target(sample: Sample) -> Sample:
        return Sample(
            inputs=sample.inputs,
            targets={**sample.targets, "age": float(sample.targets["age"]) + 15.0},
            meta=sample.meta,
            aux=sample.aux,
        )

    dataset = TableDataset(
        frame,
        inputs={"id": RawEncoder(column="id")},
        targets={"age": encoder},
        transforms=(_shift_target,),
    )
    with pytest.raises(DataError, match=r"outside.*\[0\.0, 100\.0\]"):
        _ = dataset[0]


@pytest.mark.parametrize(
    "bad_range",
    [
        [0.0],
        [0.0, 1.0, 2.0],
        [10.0, 10.0],
        [10.0, 5.0],
        [False, True],
        [0.0, float("inf")],
        [-1e40, 1e40],
        [100_000_000.0, 100_000_001.0],
        "01",
    ],
)
def test_continuous_encoder_rejects_invalid_value_range(bad_range: Any) -> None:
    with pytest.raises(ConfigError, match="value_range"):
        ContinuousEncoder(name="age", column="age", value_range=bad_range)
    with pytest.raises(ConfigError, match="duplicates"):
        ContinuousEncoder(name="dup", column=["x", "x"])
