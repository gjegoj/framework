"""Open-set identity target encoder for metric learning and retrieval tasks."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

import pandas as pd
import torch

from mlfw.core import ConfigError, DataError, TargetInfo
from mlfw.data.encoders.base import (
    TargetEncoder,
    is_missing,
    normalize_label,
    require_columns,
    target_registry,
    validate_column,
)

log = logging.getLogger(__name__)


@target_registry.register("identity")
class IdentityEncoder(TargetEncoder):
    """Learns open-set identity indices from the training split and interns unseen eval identities.

    Training identities are sorted deterministically so prototype indices stay reproducible. Calling
    ``validate(frame)`` on evaluation splits pre-registers unseen identities above the training
    range before DataLoader workers spawn, without mutating ``TargetInfo``.

    Args:
        name (str): Task name injected by the registry.
        column (str): Table column containing identity labels.
    """

    def __init__(self, name: str, column: str) -> None:
        self.name = name
        self.column = validate_column(column, context=f"IdentityEncoder '{name}'")
        self._classes: tuple[str, ...] = ()
        self._train_to_idx: dict[str, int] = {}
        self._eval_to_idx: dict[str, int] = {}

    def fit(self, train_frame: pd.DataFrame) -> TargetInfo:
        """Discover sorted unique identities strictly from ``train_frame``."""
        context = f"IdentityEncoder '{self.name}'"
        require_columns(train_frame, (self.column,), context=context)

        identities = sorted(self._read_column_identities(train_frame))
        if not identities:
            raise DataError(f"{context}: no identities found in training split.")

        self._classes = tuple(identities)
        self._train_to_idx = {identity: idx for idx, identity in enumerate(self._classes)}
        self._eval_to_idx = {}
        log.info("IdentityEncoder '%s': learned %d training identities", self.name, len(self._classes))
        return TargetInfo(
            name=self.name,
            class_names=self._classes,
            open_set=True,
        )

    def validate(self, frame: pd.DataFrame) -> None:
        """Deterministically intern unseen evaluation identities before workers spawn."""
        context = f"IdentityEncoder '{self.name}'"
        if not self._train_to_idx:
            raise ConfigError(f"{context} must be fitted before validate().")
        require_columns(frame, (self.column,), context=context)

        unseen = sorted(
            identity
            for identity in self._read_column_identities(frame)
            if identity not in self._train_to_idx and identity not in self._eval_to_idx
        )
        next_idx = len(self._train_to_idx) + len(self._eval_to_idx)
        for offset, identity in enumerate(unseen):
            self._eval_to_idx[identity] = next_idx + offset
        if unseen:
            log.info("IdentityEncoder '%s': registered %d unseen open-set eval identities", self.name, len(unseen))

    def load(self, row: Mapping[str, Any]) -> str:
        """Read and normalize one identity cell from ``row``."""
        context = f"IdentityEncoder '{self.name}'"
        if self.column not in row:
            raise ConfigError(f"{context}: column '{self.column}' not found in row.")
        return self._require_identity(row[self.column])

    def encode(self, value: Any) -> torch.Tensor:
        """Encode one normalized identity into its scalar ``int64`` index tensor."""
        context = f"IdentityEncoder '{self.name}'"
        if not self._train_to_idx:
            raise ConfigError(f"{context} must be fitted before encoding.")
        identity = self._require_identity(value)
        idx = self._train_to_idx.get(identity, self._eval_to_idx.get(identity))
        if idx is None:
            raise DataError(
                f"{context}: unknown identity '{identity}'; call validate() on eval splits before encoding.",
            )
        return torch.tensor(idx, dtype=torch.long)

    def _read_column_identities(self, frame: pd.DataFrame) -> set[str]:
        return {self._require_identity(raw) for raw in frame[self.column].tolist()}

    def _require_identity(self, raw: Any) -> str:
        if is_missing(raw):
            raise DataError(f"IdentityEncoder '{self.name}': missing identity in column '{self.column}'.")
        identity = normalize_label(raw)
        if not identity:
            raise DataError(f"IdentityEncoder '{self.name}': empty identity in column '{self.column}'.")
        return identity
