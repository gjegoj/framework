"""Pure data preparation pipeline: source -> splits -> fitted encoders -> split datasets."""

from __future__ import annotations

import logging
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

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
from mlfw.data.splits import split_table, validate_split_names

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class PreparedData:
    """Immutable result of preparing tabular splits, fitted encoders, and optional train sampler."""

    datasets: dict[str, TableDataset]
    info: DatasetInfo
    train_sampler: Sampler[int] | None = None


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
    """Prepare a dataset per split and fit target encoders on the retained training rows.

    Datasets retain the supplied encoders. Create fresh stateful encoders inside each fold
    so fitting the next fold cannot change how an earlier dataset encodes its rows.
    """
    if not inputs:
        raise ConfigError("prepare_table_data requires at least one declared input encoder.")
    validate_max_samples(max_samples)
    aux = aux or {}
    transforms = transforms or {}
    unknown_stages = sorted(stage for stage in transforms if stage not in Stage)
    if unknown_stages:
        raise ConfigError(f"Unknown transform stages {unknown_stages}; expected {sorted(Stage)}.")

    frames = _prepare_frames(source, split, max_samples)
    _validate_inputs(frames, inputs, role="input")
    _validate_inputs(frames, aux, role="aux")

    input_infos = {name: encoder.describe(name) for name, encoder in inputs.items()}
    active_targets = {name: encoder for name, encoder in targets.items() if encoder.has_column}
    target_infos = _fit_targets(frames[Stage.TRAIN], targets)
    stage_transforms = _resolve_transforms(transforms, inputs, active_targets, target_infos, aux)
    _validate_eval_targets(frames, active_targets)

    train_sampler = None
    if sampler is not None:
        train_sampler = sampler.build(frames[Stage.TRAIN])
        log.info("Using training sampler: %s", type(sampler).__name__)

    datasets = {}
    for stage, frame in frames.items():
        columns = list(dict.fromkeys(meta_columns))
        if SOURCE_COLUMN in frame.columns and SOURCE_COLUMN not in columns:
            columns.append(SOURCE_COLUMN)
        datasets[stage] = TableDataset(
            frame,
            inputs=inputs,
            targets=active_targets,
            aux=aux,
            transforms=stage_transforms.get(stage, ()),
            meta_columns=columns,
        )

    info = DatasetInfo(
        inputs=input_infos,
        targets=target_infos,
        split_sizes={stage: len(frame) for stage, frame in frames.items()},
    )
    return PreparedData(datasets=datasets, info=info, train_sampler=train_sampler)


def _prepare_frames(
    source: DataSource, split: SplitStrategy | None, max_samples: int | float | None
) -> dict[str, pd.DataFrame]:
    loaded = source.load()
    if isinstance(loaded, Mapping):
        if split is not None:
            raise ConfigError(
                "Conflicting configuration: pre-split DataSource cannot be combined with a SplitStrategy."
            )
        validate_split_names(loaded)
        frames = loaded
    elif isinstance(loaded, pd.DataFrame):
        if split is None:
            raise ConfigError("Single-table DataSource requires an explicit SplitStrategy.")
        frames = split_table(loaded, split)
    else:
        raise DataError(f"Expected DataSource to return DataFrame or dict, got {type(loaded).__name__}.")

    if Stage.TRAIN not in frames or len(frames[Stage.TRAIN]) == 0:
        raise DataError(f"Dataset must contain a non-empty '{Stage.TRAIN}' split.")
    if max_samples is not None:
        log.info("Capping each split to max_samples=%s", max_samples)
    return {stage: cap_frame(frame, max_samples) for stage, frame in frames.items() if len(frame) > 0}


def _validate_inputs(frames: Mapping[str, pd.DataFrame], encoders: Mapping[str, InputEncoder], *, role: str) -> None:
    for stage, frame in frames.items():
        for name, encoder in encoders.items():
            with _encoder_context(stage, role, name):
                encoder.validate(frame)


def _fit_targets(train_frame: pd.DataFrame, targets: Mapping[str, TargetEncoder]) -> dict[str, TargetInfo]:
    target_infos = {}
    for name, encoder in targets.items():
        with _encoder_context(Stage.TRAIN, "target", name):
            if encoder.has_column:
                info = encoder.fit(train_frame)
                if not isinstance(info, TargetInfo) or info.name != name or not info.has_target:
                    raise ConfigError("Expected TargetInfo with the same name and has_target=True.")
            else:
                try:
                    info = encoder.describe()
                except NotImplementedError as exc:
                    raise ConfigError(str(exc)) from exc
                if not isinstance(info, TargetInfo) or info.name != name or info.has_target:
                    raise ConfigError("Expected TargetInfo with the same name and has_target=False.")
        target_infos[name] = info
    return target_infos


def _validate_eval_targets(frames: Mapping[str, pd.DataFrame], targets: Mapping[str, TargetEncoder]) -> None:
    """Preserve split order because open-set encoders assign unseen IDs during validation."""
    for stage, frame in frames.items():
        if stage == Stage.TRAIN:
            continue
        for name, encoder in targets.items():
            with _encoder_context(stage, "target", name):
                encoder.validate(frame)


@contextmanager
def _encoder_context(stage: str, role: str, name: str) -> Generator[None, None, None]:
    try:
        yield
    except (ConfigError, DataError) as exc:
        raise type(exc)(f"Split '{stage}', {role} '{name}': {exc}") from exc


def _resolve_transforms(
    transforms: Mapping[str, Sequence[SampleTransform]],
    inputs: Mapping[str, InputEncoder],
    targets: Mapping[str, TargetEncoder],
    target_infos: Mapping[str, TargetInfo],
    aux: Mapping[str, InputEncoder],
) -> dict[str, tuple[SampleTransform, ...]]:
    mask_inputs = [name for name, encoder in inputs.items() if encoder.geometry is Geometry.MASK]
    if mask_inputs:
        raise ConfigError(f"Masks {mask_inputs} cannot be model inputs. Declare them in 'aux'.")

    images = tuple(name for name, encoder in inputs.items() if encoder.geometry is Geometry.IMAGE)
    target_masks = {name: encoder for name, encoder in targets.items() if target_infos[name].geometry is Geometry.MASK}
    aux_masks = {name: encoder for name, encoder in aux.items() if encoder.geometry is Geometry.MASK}
    masks_by_image = _group_masks_by_image(images, target_masks)
    aux_masks_by_image = _group_masks_by_image(images, aux_masks)

    resolved = {}
    for stage, steps in transforms.items():
        pipeline: list[SampleTransform] = []
        for step in steps:
            if isinstance(step, BatchTransformPipeline):
                raise ConfigError(
                    f"Split '{stage}': Batch transform '{type(step).__name__}' cannot run on individual samples."
                )
            if isinstance(step, ImageTransformPipeline):
                pipeline.append(step.resolve_targets(images, masks_by_image, aux_masks_by_image))
            else:
                pipeline.append(step)
        resolved[stage] = tuple(pipeline)
    return resolved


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
