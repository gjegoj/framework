"""Dataset split strategies partitioning table rows into named subsets."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from mlfw.core import CATALOG, Category, ConfigError, DataError, Registry, SplitStrategy, Stage

split_registry: Registry[SplitStrategy] = CATALOG.registry(Category.SPLITS)


def _validate_ratios(val_size: float, test_size: float) -> None:
    if not 0.0 < val_size < 1.0:
        raise ConfigError(f"Split 'val_size' must be in (0, 1), got {val_size}.")
    if not 0.0 <= test_size < 1.0:
        raise ConfigError(f"Split 'test_size' must be in [0, 1), got {test_size}.")
    if val_size + test_size >= 1.0:
        raise ConfigError(
            f"Split ratios 'val_size + test_size' must be strictly < 1.0, got {val_size} + {test_size}.",
        )


def _require_non_empty(frame: pd.DataFrame) -> None:
    if len(frame) == 0:
        raise DataError("Cannot split an empty dataset table.")


def _require_column(frame: pd.DataFrame, column: str, strategy: str) -> pd.Series[Any]:
    if column not in frame.columns:
        raise ConfigError(f"{strategy}: column '{column}' not found in dataset columns {list(frame.columns)}.")
    series = frame[column]
    if series.isna().any():
        raise DataError(f"{strategy}: column '{column}' contains missing values.")
    return series


def _split_indices(
    indices: list[int],
    *,
    val_size: float,
    test_size: float,
    seed: int,
    stratify: pd.Series[Any] | None = None,
) -> dict[str, list[int]]:
    try:
        if test_size > 0.0:
            strata = stratify.iloc[indices] if stratify is not None else None
            train_val_idx, test_idx = train_test_split(
                indices,
                test_size=test_size,
                random_state=seed,
                stratify=strata,
            )
            val_ratio = val_size / (1.0 - test_size)
            val_strata = stratify.iloc[train_val_idx] if stratify is not None else None
            train_idx, val_idx = train_test_split(
                train_val_idx,
                test_size=val_ratio,
                random_state=seed,
                stratify=val_strata,
            )
            return {
                Stage.TRAIN: [int(i) for i in train_idx],
                Stage.VAL: [int(i) for i in val_idx],
                Stage.TEST: [int(i) for i in test_idx],
            }

        strata = stratify.iloc[indices] if stratify is not None else None
        train_idx, val_idx = train_test_split(
            indices,
            test_size=val_size,
            random_state=seed,
            stratify=strata,
        )
    except ValueError as exc:
        raise DataError(f"Failed to split dataset: {exc}") from exc

    return {
        Stage.TRAIN: [int(i) for i in train_idx],
        Stage.VAL: [int(i) for i in val_idx],
    }


@split_registry.register("column")
class ColumnSplit(SplitStrategy):
    """Partitions rows according to explicit subset labels in a table column."""

    def __init__(self, column: str = "split", mapping: Mapping[str, str] | None = None) -> None:
        self.column = column
        self.mapping = dict(mapping) if mapping is not None else None

    def split(self, frame: pd.DataFrame) -> dict[str, list[int]]:
        """Group row indices by column value, optionally normalized through `mapping`."""
        _require_non_empty(frame)
        series = _require_column(frame, self.column, "ColumnSplit")

        subsets: dict[str, list[int]] = {}
        for pos, raw_val in enumerate(series.tolist()):
            raw_label = str(raw_val).strip()
            subset_name = self.mapping.get(raw_label, raw_label) if self.mapping is not None else raw_label
            subsets.setdefault(subset_name, []).append(pos)

        if not subsets.get(Stage.TRAIN):
            raise DataError(f"ColumnSplit produced no '{Stage.TRAIN}' rows from column '{self.column}'.")
        return subsets


@split_registry.register("random")
class RandomSplit(SplitStrategy):
    """Randomly partitions rows into `train`, `val`, and optional `test` subsets."""

    def __init__(self, val_size: float = 0.2, test_size: float = 0.0, seed: int = 42) -> None:
        _validate_ratios(val_size, test_size)
        self.val_size = val_size
        self.test_size = test_size
        self.seed = seed

    def split(self, frame: pd.DataFrame) -> dict[str, list[int]]:
        """Randomly split positional row indices."""
        _require_non_empty(frame)
        return _split_indices(
            list(range(len(frame))),
            val_size=self.val_size,
            test_size=self.test_size,
            seed=self.seed,
        )


@split_registry.register("stratified")
class StratifiedSplit(SplitStrategy):
    """Class-stratified partition preserving target proportions across subsets."""

    def __init__(
        self,
        column: str,
        val_size: float = 0.2,
        test_size: float = 0.0,
        seed: int = 42,
    ) -> None:
        _validate_ratios(val_size, test_size)
        self.column = column
        self.val_size = val_size
        self.test_size = test_size
        self.seed = seed

    def split(self, frame: pd.DataFrame) -> dict[str, list[int]]:
        """Stratify positional row indices by `self.column`."""
        _require_non_empty(frame)
        labels = _require_column(frame, self.column, "StratifiedSplit")
        return _split_indices(
            list(range(len(frame))),
            val_size=self.val_size,
            test_size=self.test_size,
            seed=self.seed,
            stratify=labels,
        )


@split_registry.register("group")
class GroupSplit(SplitStrategy):
    """Group-aware partition guaranteeing no group ID leaks across subsets."""

    def __init__(
        self,
        column: str,
        val_size: float = 0.2,
        test_size: float = 0.0,
        seed: int = 42,
    ) -> None:
        _validate_ratios(val_size, test_size)
        self.column = column
        self.val_size = val_size
        self.test_size = test_size
        self.seed = seed

    def split(self, frame: pd.DataFrame) -> dict[str, list[int]]:
        """Partition positional row indices without sharing `self.column` groups across splits."""
        _require_non_empty(frame)
        groups = _require_column(frame, self.column, "GroupSplit")
        indices = list(range(len(frame)))

        try:
            if self.test_size > 0.0:
                test_splitter = GroupShuffleSplit(n_splits=1, test_size=self.test_size, random_state=self.seed)
                tv_pos, test_pos = next(test_splitter.split(indices, groups=groups))
                train_val_idx = [int(indices[i]) for i in tv_pos]
                test_idx = [int(indices[i]) for i in test_pos]

                val_ratio = self.val_size / (1.0 - self.test_size)
                val_splitter = GroupShuffleSplit(n_splits=1, test_size=val_ratio, random_state=self.seed + 1)
                tr_rel, val_rel = next(val_splitter.split(train_val_idx, groups=groups.iloc[train_val_idx]))
                return {
                    Stage.TRAIN: [train_val_idx[int(i)] for i in tr_rel],
                    Stage.VAL: [train_val_idx[int(i)] for i in val_rel],
                    Stage.TEST: test_idx,
                }

            val_splitter = GroupShuffleSplit(n_splits=1, test_size=self.val_size, random_state=self.seed)
            tr_pos, val_pos = next(val_splitter.split(indices, groups=groups))
        except ValueError as exc:
            raise DataError(f"GroupSplit failed for column '{self.column}': {exc}") from exc

        return {
            Stage.TRAIN: [int(indices[i]) for i in tr_pos],
            Stage.VAL: [int(indices[i]) for i in val_pos],
        }
