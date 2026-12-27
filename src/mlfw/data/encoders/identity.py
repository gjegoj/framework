"""Open-set identity target encoder for metric learning and retrieval tasks."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

import pandas as pd
import torch

from mlfw.core import ConfigError, DataError, TargetEncoder, TargetInfo
from mlfw.data.columns import is_missing, normalize_label, read_cell, require_columns, validate_column
from mlfw.data.registry import target_registry

log = logging.getLogger(__name__)


@target_registry.register("identity")
class IdentityEncoder(TargetEncoder):
    """Assign indices to training IDs first, then to unseen evaluation IDs.

    Training identities are sorted deterministically so prototype indices stay reproducible. Calling
    ``validate(frame)`` on evaluation splits pre-registers unseen identities above the training range before DataLoader
    workers spawn, without mutating ``TargetInfo``.

    Args:
        name (str): Task key supplied by the experiment builder.
        column (str | None): Table column containing identity labels, or None for a descriptor without labels.
    """

    def __init__(self, name: str, column: str | None) -> None:
        self.name = name
        self._context = f"IdentityEncoder '{name}'"
        self.column = None if column is None else validate_column(column, context=self._context)
        self.classes: tuple[str, ...] = ()
        self._train_to_idx: dict[str, int] = {}
        self._eval_to_idx: dict[str, int] = {}

    @property
    def has_column(self) -> bool:
        return self.column is not None

    def describe(self) -> TargetInfo:
        """Describe the embedding head without fitting the training-only identity vocabulary."""
        return TargetInfo(self.name, has_target=False)

    def fit(self, train_frame: pd.DataFrame) -> TargetInfo:
        """Discover sorted unique identities strictly from ``train_frame``."""
        identities = sorted(self._read_column_identities(train_frame))
        if not identities:
            raise DataError(f"{self._context}: no identities found in training split.")

        self.classes = tuple(identities)
        self._train_to_idx = {identity: idx for idx, identity in enumerate(self.classes)}
        self._eval_to_idx = {}
        log.info("IdentityEncoder '%s': learned %d training identities", self.name, len(self.classes))
        return TargetInfo(
            name=self.name,
            classes=self.classes,
            open_set=True,
        )

    def validate(self, frame: pd.DataFrame) -> None:
        """Assign indices to unseen evaluation IDs before workers spawn."""
        if not self._train_to_idx:
            self._require_column()
            raise ConfigError(f"{self._context} must be fitted before validate().")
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
        return self._require_identity(read_cell(row, self._require_column(), context=self._context, allow_missing=True))

    def encode(self, value: Any) -> torch.Tensor:
        """Encode one normalized identity into its scalar ``int64`` index tensor."""
        if not self._train_to_idx:
            self._require_column()
            raise ConfigError(f"{self._context} must be fitted before encoding.")
        identity = self._require_identity(value)
        idx = self._train_to_idx.get(identity, self._eval_to_idx.get(identity))
        if idx is None:
            raise DataError(
                f"{self._context}: unknown identity '{identity}'; call validate() on eval splits before encoding.",
            )
        return torch.tensor(idx, dtype=torch.long)

    def _require_column(self) -> str:
        if self.column is None:
            raise ConfigError(f"{self._context}: column is None; cannot read table data.")
        return self.column

    def _read_column_identities(self, frame: pd.DataFrame) -> set[str]:
        column = self._require_column()
        require_columns(frame, (column,), context=self._context)
        return {self._require_identity(raw) for raw in frame[column].tolist()}

    def _require_identity(self, raw: Any) -> str:
        if is_missing(raw):
            raise DataError(f"{self._context}: missing identity in column '{self.column}'.")
        identity = normalize_label(raw)
        if not identity:
            raise DataError(f"{self._context}: empty identity in column '{self.column}'.")
        return identity
