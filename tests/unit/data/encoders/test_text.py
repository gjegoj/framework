"""Unit tests for TextEncoder."""

import pytest

from mlfw.core import ConfigError, DataError, Modality
from mlfw.data.encoders import TextEncoder, input_registry


def test_text_encoder_is_registered() -> None:
    assert input_registry.get("text") is TextEncoder


def test_text_encoder_describes_loads_and_encodes_strings() -> None:
    encoder = TextEncoder(column="caption")
    assert encoder.describe("caption").modality is Modality.TEXT
    loaded = encoder.load({"caption": 123})
    assert loaded == "123"
    assert encoder.encode(loaded) == "123"


@pytest.mark.parametrize(
    ("row", "expected_exc", "msg_fragment"),
    [
        ({}, ConfigError, "not found"),
        ({"caption": None}, DataError, "missing value"),
    ],
)
def test_text_encoder_distinguishes_missing_column_and_null_value(
    row: dict[str, object],
    expected_exc: type[Exception],
    msg_fragment: str,
) -> None:
    encoder = TextEncoder(column="caption")
    with pytest.raises(expected_exc, match=msg_fragment):
        encoder.load(row)
