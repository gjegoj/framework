"""Pure data preparation pipeline: source -> splits -> fitted encoders -> split datasets."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import pandas as pd
from torch.utils.data import Sampler

from mlfw.core import (
    ConfigError,
    DataError,
    DatasetInfo,
    DataSource,
    InputEncoder,
    SampleTransform,
    SplitStrategy,
    Stage,
    TargetEncoder,
    TargetInfo,
)
from mlfw.data.dataset import TableDataset
from mlfw.data.samplers import TrainSampler
from mlfw.data.sources import SOURCE_COLUMN, cap_frame, validate_max_samples

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class PreparedData:
    """Immutable result of preparing tabular splits, fitted encoders, and optional train sampler."""

    datasets: dict[str, TableDataset]
    info: DatasetInfo
    train_sampler: Sampler[int] | None = None


def _load_split_frames(source: DataSource, split: SplitStrategy | None) -> dict[str, pd.DataFrame]:
    loaded = source.load()
    if isinstance(loaded, Mapping):
        if split is not None:
            raise ConfigError(
                "Conflicting configuration: pre-split DataSource cannot be combined with a SplitStrategy.",
            )
        return {str(name): frame.reset_index(drop=True) for name, frame in loaded.items()}

    if not isinstance(loaded, pd.DataFrame):
        raise DataError(f"Expected DataSource to return DataFrame or dict, got {type(loaded).__name__}.")
    if split is None:
        raise ConfigError("Single-table DataSource requires an explicit SplitStrategy.")

    split_indices = split.split(loaded)
    return {name: loaded.iloc[indices].reset_index(drop=True) for name, indices in split_indices.items()}


def prepare_table_data(
    source: DataSource,
    *,
    inputs: Mapping[str, InputEncoder],
    targets: Mapping[str, TargetEncoder],
    aux: Mapping[str, InputEncoder] | None = None,
    split: SplitStrategy | None = None,
    transforms: Mapping[str, Sequence[SampleTransform]] | None = None,
    sampler: TrainSampler | None = None,
    max_samples: int | float | None = None,
    meta_columns: Sequence[str] = (),
) -> PreparedData:
    """Load tabular splits, fit targets strictly on train, and build per-split `TableDataset`s."""
    if not inputs:
        raise ConfigError("prepare_table_data requires at least one declared input encoder.")
    validate_max_samples(max_samples)
    stage_transforms = dict(transforms or {})
    unknown_stages = sorted(stage for stage in stage_transforms if stage not in Stage)
    if unknown_stages:
        raise ConfigError(f"Unknown transform stages {unknown_stages}; expected {sorted(Stage)}.")

    split_frames = _load_split_frames(source, split)
    if Stage.TRAIN not in split_frames or len(split_frames[Stage.TRAIN]) == 0:
        raise DataError(f"Dataset must contain a non-empty '{Stage.TRAIN}' split.")
    split_frames = {name: frame for name, frame in split_frames.items() if len(frame) > 0}

    if max_samples is not None:
        log.info("Capping each split to max_samples=%s", max_samples)
        split_frames = {name: cap_frame(frame, max_samples) for name, frame in split_frames.items()}

    input_infos = {name: encoder.describe(name) for name, encoder in inputs.items()}
    train_frame = split_frames[Stage.TRAIN]
    target_infos = {}
    for name, encoder in targets.items():
        info = encoder.fit(train_frame)
        if not isinstance(info, TargetInfo) or info.name != name or not info.has_target:
            raise ConfigError(f"Target encoder '{name}' must return TargetInfo with the same name and has_target=True.")
        target_infos[name] = info

    for split_name, frame in split_frames.items():
        if split_name != Stage.TRAIN:
            for encoder in targets.values():
                encoder.validate(frame)

    train_sampler: Sampler[int] | None = None
    if sampler is not None:
        train_sampler = sampler.build(train_frame)
        log.info("Using training sampler: %s", type(sampler).__name__)

    datasets = {
        split_name: TableDataset(
            frame,
            inputs=inputs,
            targets=targets,
            aux=aux,
            transforms=stage_transforms.get(split_name, ()),
            meta_columns=tuple(
                dict.fromkeys((*meta_columns, *((SOURCE_COLUMN,) if SOURCE_COLUMN in frame.columns else ()))),
            ),
        )
        for split_name, frame in split_frames.items()
    }
    dataset_info = DatasetInfo(
        inputs=input_infos,
        targets=target_infos,
        split_sizes={name: len(frame) for name, frame in split_frames.items()},
    )
    return PreparedData(datasets=datasets, info=dataset_info, train_sampler=train_sampler)
