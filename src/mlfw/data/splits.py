"""Dataset split strategies partitioning table rows into named subsets."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from mlfw.core import CATALOG, Category, ConfigError, DataError, Registry, SplitStrategy, Stage
from mlfw.data.columns import normalize_label, require_column_values, validate_column

log = logging.getLogger(__name__)
split_registry: Registry[SplitStrategy] = CATALOG.registry(Category.SPLITS)


def split_table(frame: pd.DataFrame, strategy: SplitStrategy) -> dict[str, pd.DataFrame]:
    """Partition the original rows in the order returned by the strategy.

    The strategy sees zero-based positions even when the source has a custom index.
    Validate each position before selecting rows from the unmodified source.
    """
    indices = strategy.split(frame.reset_index(drop=True))
    validate_split_names(indices)
    _validate_partition(indices, len(frame))
    return {stage: frame.iloc[positions] for stage, positions in indices.items()}


def validate_split_names(splits: Mapping[str, object]) -> None:
    """Reject unknown stages, including empty splits that preparation would discard."""
    for name in splits:
        if name not in Stage:
            raise DataError(f"Unknown split {name!r}. Expected one of {sorted(Stage)}.")


def _validate_partition(splits: Mapping[str, list[int]], rows: int) -> None:
    assigned: list[str | None] = [None] * rows
    for name, positions in splits.items():
        for pos in positions:
            if isinstance(pos, bool) or not isinstance(pos, (int, np.integer)) or not 0 <= pos < rows:
                raise DataError(
                    f"Split '{name}' contains invalid row position {pos!r}. Expected an integer in [0, {rows})."
                )
            if (previous := assigned[pos]) is not None:
                raise DataError(f"Row position {pos} appears twice in splits '{previous}' and '{name}'.")
            assigned[pos] = name
    if None in assigned:
        raise DataError(f"Row position {assigned.index(None)} has no split. Filter unwanted rows in the DataSource.")


def _validate_ratio_params(val_size: float, test_size: float, seed: int) -> None:
    if isinstance(val_size, bool) or not 0.0 < val_size < 1.0:
        raise ConfigError(f"Split 'val_size' must be in (0, 1), got {val_size!r}.")
    if isinstance(test_size, bool) or not 0.0 <= test_size < 1.0:
        raise ConfigError(f"Split 'test_size' must be in [0, 1), got {test_size!r}.")
    if val_size + test_size >= 1.0:
        raise ConfigError(
            f"Split ratios 'val_size + test_size' must be strictly < 1.0, got {val_size} + {test_size}.",
        )
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ConfigError(f"Split 'seed' must be an int, got {seed!r}.")


def _require_non_empty(frame: pd.DataFrame) -> None:
    if len(frame) == 0:
        raise DataError("Cannot split an empty dataset table.")


def _format_counts(splits: Mapping[str, list[int]]) -> str:
    return ", ".join(f"{name}={len(indices)}" for name, indices in splits.items())


def _split_indices(
    n_rows: int,
    *,
    val_size: float,
    test_size: float,
    seed: int,
    context: str,
    stratify: pd.Series[Any] | None = None,
) -> dict[str, list[int]]:
    indices = np.arange(n_rows)
    try:
        if test_size > 0.0:
            train_val_idx, test_idx = train_test_split(
                indices,
                test_size=test_size,
                random_state=seed,
                stratify=stratify,
            )
            val_ratio = val_size / (1.0 - test_size)
            val_strata = stratify.iloc[train_val_idx] if stratify is not None else None
            train_idx, val_idx = train_test_split(
                train_val_idx,
                test_size=val_ratio,
                random_state=seed + 1,
                stratify=val_strata,
            )
            return {
                Stage.TRAIN: train_idx.tolist(),
                Stage.VAL: val_idx.tolist(),
                Stage.TEST: test_idx.tolist(),
            }

        train_idx, val_idx = train_test_split(
            indices,
            test_size=val_size,
            random_state=seed,
            stratify=stratify,
        )
    except ValueError as exc:
        raise DataError(f"{context}: {exc}") from exc

    return {
        Stage.TRAIN: train_idx.tolist(),
        Stage.VAL: val_idx.tolist(),
    }


@split_registry.register("column")
class ColumnSplit(SplitStrategy):
    """Partitions rows according to explicit subset labels in a table column."""

    def __init__(self, column: str = "split", mapping: Mapping[str, str] | None = None) -> None:
        self.column = validate_column(column, context="ColumnSplit")
        if mapping is None:
            self.mapping: dict[str, str] | None = None
        else:
            normalized: dict[str, str] = {}
            for raw_key, raw_target in mapping.items():
                key = str(raw_key).strip()
                target = str(raw_target).strip()
                if not key:
                    raise ConfigError("ColumnSplit: mapping keys cannot be empty.")
                if target not in Stage:
                    raise ConfigError(
                        f"ColumnSplit: mapping target '{target}' is not a valid stage; "
                        f"expected one of {sorted(Stage)}.",
                    )
                normalized[key] = target
            self.mapping = normalized

    def split(self, frame: pd.DataFrame) -> dict[str, list[int]]:
        """Group row indices by column value, optionally normalized through `mapping`."""
        _require_non_empty(frame)
        series = require_column_values(frame, self.column, context="ColumnSplit")

        subsets: dict[str, list[int]] = {}
        for pos, raw_val in enumerate(series.tolist()):
            raw_label = str(raw_val).strip()
            if not raw_label:
                raise DataError(f"ColumnSplit: empty split label at row {pos} in column '{self.column}'.")
            subset_name = self.mapping.get(raw_label, raw_label) if self.mapping is not None else raw_label
            if subset_name not in Stage:
                raise DataError(
                    f"ColumnSplit: Unknown split label '{subset_name}' in column '{self.column}'; "
                    f"expected one of {sorted(Stage)} (or configure `mapping`).",
                )
            subsets.setdefault(subset_name, []).append(pos)

        if not subsets.get(Stage.TRAIN):
            raise DataError(f"ColumnSplit produced no '{Stage.TRAIN}' rows from column '{self.column}'.")
        log.info("ColumnSplit on '%s': %s", self.column, _format_counts(subsets))
        return subsets


@split_registry.register("random")
class RandomSplit(SplitStrategy):
    """Randomly partitions rows into `train`, `val`, and optional `test` subsets."""

    def __init__(self, val_size: float = 0.2, test_size: float = 0.0, seed: int = 42) -> None:
        _validate_ratio_params(val_size, test_size, seed)
        self.val_size = val_size
        self.test_size = test_size
        self.seed = seed

    def split(self, frame: pd.DataFrame) -> dict[str, list[int]]:
        """Randomly split positional row indices."""
        _require_non_empty(frame)
        subsets = _split_indices(
            len(frame),
            val_size=self.val_size,
            test_size=self.test_size,
            seed=self.seed,
            context="RandomSplit failed",
        )
        log.info("RandomSplit (%d rows): %s", len(frame), _format_counts(subsets))
        return subsets


@split_registry.register("stratified")
class StratifiedSplit(SplitStrategy):
    """Stratify by raw column values or quantile bins. Use one spelling per class for categorical labels."""

    def __init__(
        self,
        column: str,
        val_size: float = 0.2,
        test_size: float = 0.0,
        seed: int = 42,
        bins: int | None = None,
    ) -> None:
        self.column = validate_column(column, context="StratifiedSplit")
        _validate_ratio_params(val_size, test_size, seed)
        if bins is not None and (isinstance(bins, bool) or not isinstance(bins, int) or bins < 2):
            raise ConfigError(f"StratifiedSplit: 'bins' must be an int >= 2, got {bins!r}.")
        self.val_size = val_size
        self.test_size = test_size
        self.seed = seed
        self.bins = bins

    def split(self, frame: pd.DataFrame) -> dict[str, list[int]]:
        """Stratify positional row indices by `self.column` (or quantile bins when `bins` is set)."""
        _require_non_empty(frame)
        labels = require_column_values(frame, self.column, context="StratifiedSplit")
        if self.bins is not None:
            if not pd.api.types.is_numeric_dtype(labels) or pd.api.types.is_bool_dtype(labels):
                raise DataError(
                    f"StratifiedSplit: 'bins' requires a numeric column, got dtype '{labels.dtype}' "
                    f"for '{self.column}'.",
                )
            strata = pd.qcut(labels, q=self.bins, labels=False, duplicates="drop")
            if strata.isna().any():
                raise DataError(
                    f"StratifiedSplit: column '{self.column}' has too few distinct values to form quantile bins.",
                )
            unit = f"{int(strata.nunique())} quantile bins"
        else:
            strata = labels
            unit = f"{int(labels.nunique())} classes"

        subsets = _split_indices(
            len(frame),
            val_size=self.val_size,
            test_size=self.test_size,
            seed=self.seed,
            context=f"StratifiedSplit failed for column '{self.column}'",
            stratify=strata,
        )
        log.info("Stratifying %d rows by '%s' (%s): %s", len(frame), self.column, unit, _format_counts(subsets))
        return subsets


@split_registry.register("group")
class GroupSplit(SplitStrategy):
    """Keep each group in one split. Trim text IDs as in IdentityEncoder and preserve numeric group order.

    For IDs such as ``001``, set ``dtype: {identity: string}`` on the CSV source when
    splitting by ``column: identity``. Zeros lost during import cannot be recovered here.
    """

    def __init__(
        self,
        column: str,
        val_size: float = 0.2,
        test_size: float = 0.0,
        seed: int = 42,
    ) -> None:
        self.column = validate_column(column, context="GroupSplit")
        _validate_ratio_params(val_size, test_size, seed)
        self.val_size = val_size
        self.test_size = test_size
        self.seed = seed

    def split(self, frame: pd.DataFrame) -> dict[str, list[int]]:
        """Partition positional row indices without sharing `self.column` groups across splits."""
        _require_non_empty(frame)
        groups = require_column_values(frame, self.column, context="GroupSplit")
        if not pd.api.types.is_numeric_dtype(groups):
            groups = groups.map(normalize_label)
            if groups.eq("").any():
                raise DataError(f"GroupSplit: empty group ID in column '{self.column}'.")
        indices = np.arange(len(frame))

        try:
            if self.test_size > 0.0:
                test_splitter = GroupShuffleSplit(n_splits=1, test_size=self.test_size, random_state=self.seed)
                tv_pos, test_pos = next(test_splitter.split(indices, groups=groups))

                val_ratio = self.val_size / (1.0 - self.test_size)
                val_splitter = GroupShuffleSplit(n_splits=1, test_size=val_ratio, random_state=self.seed + 1)
                tr_rel, val_rel = next(val_splitter.split(tv_pos, groups=groups.iloc[tv_pos]))
                subsets: dict[str, list[int]] = {
                    Stage.TRAIN: tv_pos[tr_rel].tolist(),
                    Stage.VAL: tv_pos[val_rel].tolist(),
                    Stage.TEST: test_pos.tolist(),
                }
            else:
                val_splitter = GroupShuffleSplit(n_splits=1, test_size=self.val_size, random_state=self.seed)
                tr_pos, val_pos = next(val_splitter.split(indices, groups=groups))
                subsets = {
                    Stage.TRAIN: tr_pos.tolist(),
                    Stage.VAL: val_pos.tolist(),
                }
        except ValueError as exc:
            raise DataError(f"GroupSplit failed for column '{self.column}': {exc}") from exc

        log.info(
            "GroupSplit %d rows by '%s' (%d groups): %s",
            len(frame),
            self.column,
            int(groups.nunique()),
            _format_counts(subsets),
        )
        return subsets
