"""Pure data preparation pipeline: source -> splits -> fitted encoders -> split datasets."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from torch.utils.data import Sampler

from mlfw.core import (
    BatchTransformPipeline,
    ConfigError,
    DataError,
    DatasetInfo,
    DataSource,
    Geometry,
    ImageAligned,
    ImageTransformPipeline,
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


def _validate_split_names(splits: Mapping[str, object]) -> None:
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


def _load_split_frames(source: DataSource, split: SplitStrategy | None) -> dict[str, pd.DataFrame]:
    loaded = source.load()
    if isinstance(loaded, Mapping):
        if split is not None:
            raise ConfigError(
                "Conflicting configuration: pre-split DataSource cannot be combined with a SplitStrategy.",
            )
        _validate_split_names(loaded)
        return {name: frame.reset_index(drop=True) for name, frame in loaded.items()}

    if not isinstance(loaded, pd.DataFrame):
        raise DataError(f"Expected DataSource to return DataFrame or dict, got {type(loaded).__name__}.")
    if split is None:
        raise ConfigError("Single-table DataSource requires an explicit SplitStrategy.")

    split_indices = split.split(loaded.reset_index(drop=True))
    _validate_split_names(split_indices)
    _validate_partition(split_indices, len(loaded))
    return {name: loaded.iloc[indices].reset_index(drop=True) for name, indices in split_indices.items()}


def _group_masks_by_image(
    images: Sequence[str], masks: Mapping[str, InputEncoder | TargetEncoder]
) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {}
    for name, encoder in masks.items():
        image = encoder.image_input if isinstance(encoder, ImageAligned) else None
        if image is None:
            if len(images) != 1:
                raise ConfigError(f"Mask '{name}' requires explicit 'image_input' with image inputs {list(images)}.")
            image = images[0]
        elif image not in images:
            raise ConfigError(
                f"Mask '{name}' references unknown or non-image input '{image}'. Expected {list(images)}."
            )
        grouped.setdefault(image, []).append(name)
    return grouped


def _resolve_transforms(
    transforms: Mapping[str, Sequence[SampleTransform]],
    inputs: Mapping[str, InputEncoder],
    targets: Mapping[str, TargetEncoder],
    target_infos: Mapping[str, TargetInfo],
    aux: Mapping[str, InputEncoder],
) -> dict[str, tuple[SampleTransform, ...]]:
    mask_inputs = [name for name, encoder in inputs.items() if encoder.geometry is Geometry.MASK]
    if mask_inputs:
        raise ConfigError(f"Mask inputs {mask_inputs} are unsupported in data.inputs. Declare them in data.aux.")
    images = tuple(name for name, encoder in inputs.items() if encoder.geometry is Geometry.IMAGE)
    masks = _group_masks_by_image(
        images, {name: targets[name] for name, info in target_infos.items() if info.geometry is Geometry.MASK}
    )
    aux_masks = _group_masks_by_image(
        images, {name: encoder for name, encoder in aux.items() if encoder.geometry is Geometry.MASK}
    )
    resolved = {}
    for stage, steps in transforms.items():
        pipeline: list[SampleTransform] = []
        for step in steps:
            if isinstance(step, BatchTransformPipeline):
                raise ConfigError(
                    f"[transforms.{stage}] Batch transform '{type(step).__name__}' cannot run on samples."
                )
            if isinstance(step, ImageTransformPipeline):
                pipeline.append(step.resolve_targets(images, masks, aux_masks))
            else:
                pipeline.append(step)
        resolved[stage] = tuple(pipeline)
    return resolved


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
    """Split tables, fit targets on train and align image transforms with fitted masks before building datasets."""
    if not inputs:
        raise ConfigError("prepare_table_data requires at least one declared input encoder.")
    validate_max_samples(max_samples)
    transforms = transforms or {}
    unknown_stages = sorted(stage for stage in transforms if stage not in Stage)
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

    stage_transforms = _resolve_transforms(transforms, inputs, targets, target_infos, aux or {})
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
