"""Core dataset statistics entities shared across data collection and callbacks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    import numpy as np

type StatsUnit = Literal["samples", "labels", "pixels"]


@dataclass(frozen=True, slots=True)
class CategoryData:
    """Raw discrete class or pixel counts for one task split."""

    counts: dict[str, int]
    total: int
    missing: int = 0
    unit: StatsUnit = "samples"


@dataclass(frozen=True, slots=True)
class NumericData:
    """Raw finite/NaN float64 values for one continuous target split."""

    values: np.ndarray[Any, Any]


@dataclass(frozen=True, slots=True)
class IdentityData:
    """Normalized non-missing identity labels in row order for one open-set target split."""

    ids: tuple[str, ...]


type TaskData = CategoryData | NumericData | IdentityData


@dataclass(frozen=True, slots=True)
class SliceStatistics:
    """Split row counts and per-task raw statistics for the whole dataset or one source."""

    splits: dict[str, int]
    tasks: dict[str, dict[str, TaskData]]


@dataclass(frozen=True, slots=True)
class DatasetStatistics:
    """Complete raw statistics extracted from prepared splits and optional sources."""

    overall: SliceStatistics
    by_source: dict[str, SliceStatistics]
    single_source: str | None = None
    skipped_masks: tuple[str, ...] = ()
    skipped_tasks: tuple[str, ...] = ()
