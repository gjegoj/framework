"""Unit tests for ContinuousEncoder."""

import pandas as pd
import pytest

from mlfw.core import ConfigError, DataError, Geometry
from mlfw.data.encoders import ContinuousEncoder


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


def test_continuous_encoder_rejects_empty_column_sequence() -> None:
    with pytest.raises(ConfigError, match="empty"):
        ContinuousEncoder(name="coords", column=[])
