"""Unit tests for open-set IdentityEncoder."""

import pandas as pd
import pytest

from mlfw.core import ConfigError, DataError
from mlfw.data.encoders import IdentityEncoder, target_registry


def test_identity_encoder_learns_train_ids_and_interns_unseen_eval_ids() -> None:
    assert target_registry.get("identity") is IdentityEncoder

    train_df = pd.DataFrame({"person": ["bob", " alice ", "bob"]})
    val_df = pd.DataFrame({"person": ["charlie", "alice", "dana"]})

    encoder = IdentityEncoder(name="person", column="person")
    info = encoder.fit(train_df)
    assert info.open_set is True
    assert info.classes == ("alice", "bob")
    assert encoder.classes == ("alice", "bob")
    assert info.num_classes == 2

    encoder.validate(val_df)
    assert encoder.encode(encoder.load({"person": "alice"})).item() == 0
    assert encoder.encode(encoder.load({"person": "bob"})).item() == 1
    assert encoder.encode(encoder.load({"person": "charlie"})).item() == 2
    assert encoder.encode(encoder.load({"person": "dana"})).item() == 3
    # Eval identities never mutate TargetInfo.
    assert info.num_classes == 2


def test_identity_encoder_refuses_missing_or_unvalidated_identities() -> None:
    with pytest.raises(ConfigError, match="column"):
        IdentityEncoder(name="id", column="   ")

    encoder = IdentityEncoder(name="id", column="person")
    with pytest.raises(DataError, match="missing identity"):
        encoder.fit(pd.DataFrame({"person": ["alice", None]}))

    encoder.fit(pd.DataFrame({"person": ["alice", "bob"]}))
    with pytest.raises(DataError, match="unknown identity"):
        encoder.encode(encoder.load({"person": "never_validated"}))
