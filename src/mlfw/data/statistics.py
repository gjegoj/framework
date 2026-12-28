"""Single-pass dataset statistics collection across splits and sources."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from mlfw.core import (
    CategoryData,
    DataError,
    DatasetStatistics,
    IdentityData,
    NumericData,
    SliceStatistics,
    TargetEncoder,
    TaskData,
)
from mlfw.data.columns import is_missing, normalize_label
from mlfw.data.dataset import TableDataset
from mlfw.data.encoders import ContinuousEncoder, IdentityEncoder, LabelEncoder, MaskEncoder, MultilabelEncoder
from mlfw.data.prepare import PreparedData
from mlfw.data.sources import SOURCE_COLUMN

log = logging.getLogger(__name__)

type _TaskResult = tuple[str, TaskData, dict[str, TaskData]]


def collect_dataset_statistics(prepared: PreparedData, *, include_masks: bool = False) -> DatasetStatistics:
    """Extract per-split and per-source statistics directly from ``PreparedData`` tables.

    Segmentation mask files are skipped unless ``include_masks=True``. When enabled, each mask
    image is decoded once per row and accumulated into both overall and source-level histograms.
    """
    sources = _discover_sources(prepared.datasets)
    multi_source = len(sources) > 1

    overall_splits: dict[str, int] = {}
    overall_tasks: dict[str, dict[str, TaskData]] = {}
    source_splits: dict[str, dict[str, int]] = {src: {} for src in sources} if multi_source else {}
    source_tasks: dict[str, dict[str, dict[str, TaskData]]] = {src: {} for src in sources} if multi_source else {}
    owners: dict[str, str] = {}
    skipped_masks: dict[str, None] = {}
    skipped_tasks: dict[str, None] = {}

    for split_name, dataset in prepared.datasets.items():
        n_rows = len(dataset)
        overall_splits[split_name] = n_rows
        row_sources = _split_row_sources(dataset) if multi_source else None
        if row_sources is not None:
            src_counts: dict[str, int] = {}
            for src in row_sources:
                src_counts[src] = src_counts.get(src, 0) + 1
            for src, count in src_counts.items():
                source_splits[src][split_name] = count

        columns = dataset.columns
        for task_name, encoder in dataset.targets.items():
            if isinstance(encoder, MaskEncoder) and not include_masks:
                skipped_masks[task_name] = None
                continue
            results = _summarize_target(
                task_name,
                encoder,
                columns,
                split_name=split_name,
                row_sources=row_sources,
            )
            if results is None:
                skipped_tasks[task_name] = None
                continue
            for key, overall_item, by_source_items in results:
                prev_owner = owners.get(key)
                if prev_owner is not None and prev_owner != task_name:
                    raise DataError(
                        f"Dataset statistics key collision on '{key}' between tasks '{prev_owner}' and '{task_name}'."
                    )
                owners[key] = task_name
                overall_tasks.setdefault(key, {})[split_name] = overall_item
                for src, item in by_source_items.items():
                    source_tasks[src].setdefault(key, {})[split_name] = item

    overall = SliceStatistics(splits=overall_splits, tasks=overall_tasks)
    by_source = (
        {src: SliceStatistics(splits=source_splits[src], tasks=source_tasks[src]) for src in sources}
        if multi_source
        else {}
    )
    return DatasetStatistics(
        overall=overall,
        by_source=by_source,
        single_source=sources[0] if len(sources) == 1 else None,
        skipped_masks=tuple(skipped_masks),
        skipped_tasks=tuple(skipped_tasks),
    )


def _discover_sources(datasets: Mapping[str, TableDataset]) -> list[str]:
    seen: dict[str, None] = {}
    for dataset in datasets.values():
        raw_sources = dataset.columns.get(SOURCE_COLUMN)
        if raw_sources is None:
            continue
        for item in raw_sources:
            seen[str(item)] = None
    return list(seen)


def _split_row_sources(dataset: TableDataset) -> tuple[str, ...] | None:
    raw_sources = dataset.columns.get(SOURCE_COLUMN)
    if raw_sources is None:
        return None
    return tuple(str(item) for item in raw_sources)


def _summarize_target(
    task_name: str,
    encoder: TargetEncoder,
    columns: Mapping[str, Sequence[Any]],
    *,
    split_name: str,
    row_sources: Sequence[str] | None,
) -> list[_TaskResult] | None:
    if isinstance(encoder, LabelEncoder):
        return _summarize_labels(task_name, encoder, columns, row_sources)
    if isinstance(encoder, MultilabelEncoder):
        return _summarize_multilabel(task_name, encoder, columns, row_sources)
    if isinstance(encoder, ContinuousEncoder):
        return _summarize_continuous(task_name, encoder, columns, row_sources)
    if isinstance(encoder, MaskEncoder):
        return _summarize_masks(task_name, encoder, columns, split_name=split_name, row_sources=row_sources)
    if isinstance(encoder, IdentityEncoder):
        return _summarize_identities(task_name, encoder, columns, row_sources)
    return None


def _summarize_labels(
    task_name: str,
    encoder: LabelEncoder,
    columns: Mapping[str, Sequence[Any]],
    row_sources: Sequence[str] | None,
) -> list[_TaskResult]:
    col = encoder.column
    if col is None or col not in columns:
        return []
    values = columns[col]
    counts = dict.fromkeys(encoder.classes, 0)
    missing = 0
    src_counts: dict[str, dict[str, int]] = {}
    src_missing: dict[str, int] = {}

    for idx, raw in enumerate(values):
        src = row_sources[idx] if row_sources is not None else None
        if src is not None and src not in src_counts:
            src_counts[src] = dict.fromkeys(encoder.classes, 0)
            src_missing[src] = 0
        if is_missing(raw):
            missing += 1
            if src is not None:
                src_missing[src] += 1
            continue
        label = normalize_label(raw)
        counts[label] = counts.get(label, 0) + 1
        if src is not None:
            sc = src_counts[src]
            sc[label] = sc.get(label, 0) + 1

    overall = CategoryData(counts=counts, total=len(values) - missing, missing=missing, unit="samples")
    by_source: dict[str, TaskData] = {
        src: CategoryData(
            counts=sc,
            total=sum(sc.values()),
            missing=src_missing[src],
            unit="samples",
        )
        for src, sc in src_counts.items()
    }
    return [(task_name, overall, by_source)]


def _summarize_multilabel(
    task_name: str,
    encoder: MultilabelEncoder,
    columns: Mapping[str, Sequence[Any]],
    row_sources: Sequence[str] | None,
) -> list[_TaskResult]:
    if encoder.column is None:
        return []
    cols = (encoder.column,) if isinstance(encoder.column, str) else encoder.column
    if any(col not in columns for col in cols):
        return []

    n_rows = len(columns[cols[0]])
    counts = dict.fromkeys(encoder.classes, 0)
    src_counts: dict[str, dict[str, int]] = {}
    src_rows: dict[str, int] = {}
    row: dict[str, Any] = {}

    for idx in range(n_rows):
        for col in cols:
            row[col] = columns[col][idx]
        # MultilabelEncoder.encode sets 1.0 idempotently, so duplicate labels in one row count once.
        active = set(encoder.load(row))
        src = row_sources[idx] if row_sources is not None else None
        if src is not None:
            if src not in src_counts:
                src_counts[src] = dict.fromkeys(encoder.classes, 0)
                src_rows[src] = 0
            src_rows[src] += 1
            sc = src_counts[src]
        else:
            sc = None
        for label in active:
            counts[label] = counts.get(label, 0) + 1
            if sc is not None:
                sc[label] = sc.get(label, 0) + 1

    overall = CategoryData(counts=counts, total=n_rows, missing=0, unit="labels")
    by_source: dict[str, TaskData] = {
        src: CategoryData(counts=sc, total=src_rows[src], missing=0, unit="labels") for src, sc in src_counts.items()
    }
    return [(task_name, overall, by_source)]


def _summarize_continuous(
    task_name: str,
    encoder: ContinuousEncoder,
    columns: Mapping[str, Sequence[Any]],
    row_sources: Sequence[str] | None,
) -> list[_TaskResult]:
    if not encoder.columns:
        return []
    single = len(encoder.columns) == 1
    src_indices: dict[str, np.ndarray[Any, Any]] = {}
    if row_sources is not None:
        grouped: dict[str, list[int]] = {}
        for idx, src in enumerate(row_sources):
            grouped.setdefault(src, []).append(idx)
        src_indices = {src: np.asarray(idxs, dtype=np.int64) for src, idxs in grouped.items()}

    results: list[_TaskResult] = []
    for col in encoder.columns:
        if col not in columns:
            continue
        parsed = np.asarray(columns[col], dtype=np.float64)
        key = task_name if single else f"{task_name}/{col}"
        by_source: dict[str, TaskData] = {src: NumericData(values=parsed[idxs]) for src, idxs in src_indices.items()}
        results.append((key, NumericData(values=parsed), by_source))
    return results


def _summarize_masks(
    task_name: str,
    encoder: MaskEncoder,
    columns: Mapping[str, Sequence[Any]],
    *,
    split_name: str,
    row_sources: Sequence[str] | None,
) -> list[_TaskResult]:
    col = encoder.column
    if col is None or col not in columns:
        return []
    num_classes = len(encoder.classes)
    ignore_index = encoder.ignore_index
    total_hist = np.zeros(num_classes, dtype=np.int64)
    total_ignored = 0
    total_unknown = 0
    src_hists: dict[str, np.ndarray[Any, Any]] = {}
    src_ignored: dict[str, int] = {}

    for idx, raw_path in enumerate(columns[col]):
        mask = encoder.load({col: raw_path})
        ignored_mask = mask == ignore_index if ignore_index is not None else None
        ignored = int(ignored_mask.sum()) if ignored_mask is not None else 0
        valid = (mask >= 0) & (mask < num_classes)
        if ignored_mask is not None:
            valid &= ~ignored_mask
        hist = np.bincount(mask[valid].ravel(), minlength=num_classes)[:num_classes]
        unknown = int(mask.size - ignored - int(hist.sum()))
        total_hist += hist
        total_ignored += ignored
        total_unknown += unknown

        if row_sources is not None:
            src = row_sources[idx]
            if src not in src_hists:
                src_hists[src] = np.zeros(num_classes, dtype=np.int64)
                src_ignored[src] = 0
            src_hists[src] += hist
            src_ignored[src] += ignored

    if total_unknown > 0:
        log.warning(
            "DatasetSummary mask task '%s' (split '%s') has %d pixel(s) outside 0..%d%s.",
            task_name,
            split_name,
            total_unknown,
            num_classes - 1,
            f" (ignore_index={ignore_index})" if ignore_index is not None else "",
        )

    overall = _mask_category(encoder.classes, total_hist, total_ignored)
    by_source: dict[str, TaskData] = {
        src: _mask_category(encoder.classes, hist, src_ignored[src]) for src, hist in src_hists.items()
    }
    return [(task_name, overall, by_source)]


def _mask_category(classes: Sequence[str], hist: np.ndarray[Any, Any], missing: int) -> CategoryData:
    counts = {label: int(hist[idx]) for idx, label in enumerate(classes)}
    return CategoryData(counts=counts, total=int(hist.sum()), missing=missing, unit="pixels")


def _summarize_identities(
    task_name: str,
    encoder: IdentityEncoder,
    columns: Mapping[str, Sequence[Any]],
    row_sources: Sequence[str] | None,
) -> list[_TaskResult]:
    col = encoder.column
    if col is None or col not in columns:
        return []
    overall_ids: list[str] = []
    src_ids: dict[str, list[str]] = {}
    for idx, raw in enumerate(columns[col]):
        if is_missing(raw):
            continue
        identity = normalize_label(raw)
        if not identity:
            continue
        overall_ids.append(identity)
        if row_sources is not None:
            src_ids.setdefault(row_sources[idx], []).append(identity)

    by_source: dict[str, TaskData] = {src: IdentityData(ids=tuple(ids)) for src, ids in src_ids.items()}
    return [(task_name, IdentityData(ids=tuple(overall_ids)), by_source)]
