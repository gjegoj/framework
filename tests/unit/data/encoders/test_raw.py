"""Unit tests for RawEncoder."""

import numpy as np
import pytest

from mlfw.core import ConfigError, DataError, Geometry, Modality
from mlfw.data.encoders import RawEncoder, input_registry


def test_raw_encoder_is_registered_and_preserves_python_types() -> None:
    assert input_registry.get("raw") is RawEncoder
    encoder = RawEncoder(column="factor")
    assert encoder.geometry is Geometry.NONE
    assert encoder.describe("factor").modality is Modality.TABULAR
    assert encoder.load({"factor": 2.5}) == 2.5
    assert encoder.encode(2.5) == 2.5


@pytest.mark.parametrize(
    ("row", "expected_exc", "msg_fragment"),
    [
        ({}, ConfigError, "not found"),
        ({"factor": None}, DataError, "missing value"),
        ({"factor": np.nan}, DataError, "missing value"),
    ],
)
def test_raw_encoder_rejects_missing_column_and_missing_values_by_default(
    row: dict[str, object],
    expected_exc: type[Exception],
    msg_fragment: str,
) -> None:
    encoder = RawEncoder(column="factor")
    with pytest.raises(expected_exc, match=msg_fragment):
        encoder.load(row)


def test_raw_encoder_allow_missing_maps_nulls_to_none_but_still_requires_column() -> None:
    encoder = RawEncoder(column="factor", allow_missing=True)
    assert encoder.load({"factor": None}) is None
    assert encoder.load({"factor": float("nan")}) is None
    assert encoder.load({"factor": 0}) == 0
    with pytest.raises(ConfigError, match="not found"):
        encoder.load({})
