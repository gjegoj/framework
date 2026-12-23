"""Data preparation, transform wiring, input grouping, and batch-transform validation."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence, Sized
from dataclasses import dataclass
from typing import Any

from mlfw.callbacks._schedule import resolve_epoch_threshold
from mlfw.config import ComponentConfig, ExperimentConfig, instantiate
from mlfw.core import (
    BatchTransform,
    BatchTransformPipeline,
    Category,
    ComponentCatalog,
    ConfigError,
    ImageTransformPipeline,
    Modality,
    SampleTransform,
    Stage,
)
from mlfw.data import PreparedData, prepare_table_data
from mlfw.losses import iter_loss_terms
from mlfw.tasks import Task
from mlfw.transforms import is_sample_only_transform, validate_named_images


@dataclass(frozen=True, slots=True)
class InputGrouping:
    """Resolved image grouping and repeated-view layout derived once during data preparation."""

    group_size: int = 1
    views: int = 1
    named: bool = False

    @property
    def is_grouped(self) -> bool:
        """Return whether inputs represent multiple images or repeated views per sample."""
        return self.group_size > 1


def build_data(
    config: ExperimentConfig,
    catalog: ComponentCatalog,
    *,
    for_training: bool = True,
) -> tuple[PreparedData, InputGrouping]:
    """Prepare datasets, check image-grouping rules, and return resolved grouping metadata."""
    source = instantiate(config.data.source, catalog.lookup(Category.SOURCES))
    input_registry = catalog.lookup(Category.INPUTS)
    inputs = {name: instantiate(encoder, input_registry) for name, encoder in config.data.inputs.items()}
    aux = {name: instantiate(encoder, input_registry) for name, encoder in config.data.aux.items()}
    targets = {
        name: instantiate(task.target_encoder, catalog.lookup(Category.TARGETS), name=name)
        for name, task in config.tasks.items()
        if task.target_encoder is not None
    }
    split = instantiate(config.data.split, catalog.lookup(Category.SPLITS)) if config.data.split is not None else None
    sampler = (
        instantiate(config.data.loader.sampler, catalog.lookup(Category.SAMPLERS))
        if for_training and config.data.loader.sampler is not None
        else None
    )

    prepared = prepare_table_data(
        source,
        inputs=inputs,
        targets=targets,
        aux=aux,
        split=split,
        transforms=_build_transforms(config, catalog),
        sampler=sampler,
        max_samples=config.data.max_samples,
    )
    grouped_inputs = config.model.grouped_inputs
    image_inputs = {key for key, info in prepared.info.inputs.items() if info.modality == Modality.IMAGE}
    if grouped_inputs is not None and set(grouped_inputs) != image_inputs:
        raise ConfigError(
            f"model.inputs must match the image inputs {sorted(image_inputs)}, got {list(grouped_inputs)}."
        )
    views = _resolve_image_views(prepared, grouped_inputs)
    grouping = InputGrouping(
        group_size=len(grouped_inputs) if grouped_inputs is not None else views,
        views=views,
        named=grouped_inputs is not None,
    )
    if grouping.is_grouped:
        _validate_grouped_data(
            config,
            prepared,
            inputs=inputs,
            aux=aux,
            image_inputs=image_inputs,
            grouping=grouping,
            for_training=for_training,
        )
    return prepared, grouping


def validate_in_batch_negatives(
    config: ExperimentConfig,
    prepared: PreparedData,
    *,
    stages: Collection[Stage] = tuple(Stage),
) -> None:
    """Reject sampler and batch-size settings that break in-batch negative objectives."""
    active = set(stages)
    if Stage.TRAIN in active and prepared.train_sampler is not None:
        raise ConfigError("In-batch negatives are incompatible with a custom sampler.")
    loader = config.data.loader
    batch_size = loader.batch_size
    if batch_size < 2:
        raise ConfigError("In-batch negatives require batch_size >= 2.")
    for split, rows in prepared.info.split_sizes.items():
        if split not in active:
            continue
        if rows < 2 or ((split != Stage.TRAIN or not loader.drop_last) and rows % batch_size == 1):
            raise ConfigError(
                f"Split '{split}' leaves a singleton batch with {rows} rows and batch_size={batch_size}. "
                "Change the split or batch size, or use drop_last for training."
            )


def build_batch_transform(
    config: ExperimentConfig,
    catalog: ComponentCatalog,
    *,
    prepared: PreparedData,
    tasks: Mapping[str, Task],
    grouping: InputGrouping,
) -> tuple[BatchTransform | None, int | None]:
    """Instantiate and validate an optional batch transform and its epoch cutoff."""
    batch_transform_config = config.transforms.batch
    if batch_transform_config is None:
        return None, None
    if grouping.is_grouped:
        raise ConfigError("transforms.batch is not supported with grouped or multi-view inputs.")

    transform = instantiate(batch_transform_config, catalog.lookup(Category.TRANSFORMS))
    if isinstance(transform, ImageTransformPipeline) or is_sample_only_transform(transform):
        raise ConfigError(
            f"transforms.batch ({batch_transform_config.target}) must be a batch transform, "
            f"got sample transform {type(transform).__name__}."
        )
    if not callable(transform):
        raise ConfigError(
            f"transforms.batch ({batch_transform_config.target}) must be callable, got {type(transform).__name__}."
        )
    if isinstance(transform, BatchTransformPipeline):
        transform = transform.resolve_targets(prepared.info)
    if getattr(transform, "mixes_targets", False):
        _validate_target_mixing_compatibility(batch_transform_config.target, tasks)

    until_epoch = resolve_epoch_threshold(
        batch_transform_config.until,
        config.training.max_epochs,
        field="transforms.batch.until",
    )
    return transform, until_epoch


def _build_transforms(config: ExperimentConfig, catalog: ComponentCatalog) -> dict[str, list[SampleTransform]]:
    registry = catalog.lookup(Category.TRANSFORMS)
    transforms: dict[str, list[SampleTransform]] = {}
    for stage in Stage:
        stage_config = getattr(config.transforms, stage)
        if stage_config is None:
            continue
        items = (stage_config,) if isinstance(stage_config, ComponentConfig) else stage_config
        steps = [instantiate(item, registry) for item in items]
        if config.model.grouped_inputs is not None:
            steps.append(validate_named_images)
        transforms[stage] = steps
    return transforms


def _resolve_image_views(prepared: PreparedData, grouped_inputs: Sequence[str] | None) -> int:
    """Check declared image coverage and draw counts across active splits without sampling."""
    if grouped_inputs is not None:
        expected = set(grouped_inputs)
        for split, dataset in prepared.datasets.items():
            pipelines = [step for step in dataset.transforms if isinstance(step, ImageTransformPipeline)]
            if any(pipeline.views != 1 for pipeline in pipelines):
                raise ConfigError(f"transforms.{split} requires views=1 for named images.")
            covered = {key for pipeline in pipelines for key in pipeline.inputs or ()}
            if covered != expected:
                raise ConfigError(
                    f"transforms.{split} does not match model.inputs: "
                    f"missing {sorted(expected - covered)}, unknown {sorted(covered - expected)}."
                )
        return 1

    views: int | None = None
    for split, dataset in prepared.datasets.items():
        steps = dataset.transforms
        pipelines = [step for step in steps if isinstance(step, ImageTransformPipeline)]
        count = max((pipeline.views for pipeline in pipelines), default=1)
        if count > 1 and len(steps) != 1:
            raise ConfigError(f"transforms.{split} requires a single pipeline for repeated views.")
        if views is not None and count != views:
            raise ConfigError(f"transforms.{split} has views={count}, expected views={views} on all splits.")
        views = count
    return views or 1


def _validate_grouped_data(
    config: ExperimentConfig,
    prepared: PreparedData,
    *,
    inputs: Mapping[str, Any],
    aux: Mapping[str, Any],
    image_inputs: set[str],
    grouping: InputGrouping,
    for_training: bool,
) -> None:
    if aux or image_inputs != inputs.keys():
        raise ConfigError("Grouped tasks require image inputs only and do not support data.aux.")
    if not grouping.named and len(inputs) != 1:
        raise ConfigError("Repeated views require one image input. Use model.inputs for named images.")
    if len(config.tasks) != 1:
        raise ConfigError("Grouped image experiments require exactly one task.")
    if for_training:
        loader = config.data.loader
        draws = prepared.train_sampler if prepared.train_sampler is not None else prepared.datasets[Stage.TRAIN]
        minimum = loader.batch_size if loader.drop_last else 1
        if isinstance(draws, Sized) and len(draws) < minimum:
            raise ConfigError(f"Training loader is empty with {len(draws)} draws and batch_size={loader.batch_size}.")


def _validate_target_mixing_compatibility(transform_target: str, tasks: Mapping[str, Task]) -> None:
    for task_name, task in tasks.items():
        for path, term in iter_loss_terms(task.require_loss(), f"tasks.{task_name}.loss"):
            if getattr(term, "requires_hard_targets", False):
                raise ConfigError(
                    f"transforms.batch ({transform_target}) mixes targets, which is incompatible with "
                    f"{path} ({type(term).__name__}).",
                )
