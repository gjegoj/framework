"""LightningDataModule orchestrating prepare() -> DatasetInfo and split DataLoaders."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import lightning
import pandas as pd
import torch
from torch.utils.data import DataLoader, Sampler

from mlfw.core import (
    ConfigError,
    DataError,
    DatasetInfo,
    DataSource,
    Geometry,
    InputEncoder,
    Sample,
    SampleTransform,
    SpatialMaskTarget,
    SplitAwareTarget,
    SplitStrategy,
    Stage,
    TargetEncoder,
)
from mlfw.data.dataset import TableDataset, collate_batch
from mlfw.data.samplers import TrainSampler
from mlfw.data.sources import cap_frame

_RESERVED_LOADER_KEYS: frozenset[str] = frozenset({"dataset", "batch_size", "shuffle", "sampler", "collate_fn"})


def _group_masks_by_image_input(
    inputs: Mapping[str, InputEncoder],
    targets: Mapping[str, TargetEncoder],
) -> dict[str, tuple[str, ...]]:
    image_inputs = [name for name, encoder in inputs.items() if encoder.geometry is Geometry.IMAGE]
    masks_by_image: dict[str, list[str]] = {}

    for target_name, encoder in targets.items():
        if encoder.geometry is not Geometry.MASK:
            continue
        target_image = encoder.image_input if isinstance(encoder, SpatialMaskTarget) else None
        if target_image is None:
            if len(image_inputs) != 1:
                raise ConfigError(
                    f"Mask target '{target_name}' requires explicit 'image_input' when dataset has "
                    f"{len(image_inputs)} image inputs ({image_inputs}).",
                )
            target_image = image_inputs[0]
        elif target_image not in image_inputs:
            raise ConfigError(
                f"Mask target '{target_name}' references unknown or non-image input '{target_image}'; "
                f"available image inputs: {image_inputs}.",
            )
        masks_by_image.setdefault(target_image, []).append(target_name)

    return {image_key: tuple(mask_keys) for image_key, mask_keys in masks_by_image.items()}


class TableDataModule(lightning.LightningDataModule):
    """Manages source loading, splitting, train-only target fitting, and DataLoaders."""

    def __init__(
        self,
        source: DataSource,
        *,
        inputs: Mapping[str, InputEncoder],
        targets: Mapping[str, TargetEncoder],
        split: SplitStrategy | None = None,
        transforms: Mapping[str, Mapping[str, SampleTransform | Sequence[SampleTransform]]] | None = None,
        batch_size: int = 32,
        loader_kwargs: Mapping[str, Any] | None = None,
        sampler: TrainSampler | None = None,
        max_samples: int | None = None,
        meta_columns: Sequence[str] = (),
    ) -> None:
        super().__init__()
        if not inputs:
            raise ConfigError("TableDataModule requires at least one declared input encoder.")
        if batch_size < 1:
            raise ConfigError(f"TableDataModule: batch_size must be >= 1, got {batch_size}.")
        if max_samples is not None and max_samples < 1:
            raise ConfigError(f"TableDataModule: max_samples must be >= 1, got {max_samples}.")
        extra_loader = dict(loader_kwargs or {})
        forbidden_loader = sorted(_RESERVED_LOADER_KEYS & set(extra_loader))
        if forbidden_loader:
            raise ConfigError(f"TableDataModule: loader_kwargs cannot override {forbidden_loader}.")
        num_workers = extra_loader.get("num_workers", 0)
        if not isinstance(num_workers, int) or isinstance(num_workers, bool) or num_workers < 0:
            raise ConfigError(f"TableDataModule: num_workers must be >= 0, got {num_workers!r}.")
        unknown_inputs = sorted(set(transforms or {}) - set(inputs))
        if unknown_inputs:
            raise ConfigError(f"Unknown transform inputs {unknown_inputs}; declared inputs: {sorted(inputs)}.")
        stage_names = {stage.value for stage in Stage}
        unknown_stages = sorted(
            {stage for split_map in (transforms or {}).values() for stage in split_map} - stage_names,
        )
        if unknown_stages:
            raise ConfigError(f"Unknown transform stages {unknown_stages}; expected {sorted(stage_names)}.")

        self._source = source
        self._inputs = dict(inputs)
        self._targets = dict(targets)
        self._split = split
        self._transforms = {inp: dict(split_map) for inp, split_map in (transforms or {}).items()}
        self._batch_size = batch_size
        self._drop_last = bool(extra_loader.pop("drop_last", False))
        self._loader_kwargs = extra_loader
        self._sampler = sampler
        self._max_samples = max_samples
        self._meta_columns = tuple(meta_columns)

        self._dataset_info: DatasetInfo | None = None
        self._datasets: dict[str, TableDataset] = {}
        self._train_sampler: Sampler[int] | None = None

    @property
    def dataset_info(self) -> DatasetInfo:
        """Return prepared `DatasetInfo` or fail fast if `prepare()` has not run."""
        if self._dataset_info is None:
            raise ConfigError("TableDataModule.prepare() must be called before accessing dataset_info.")
        return self._dataset_info

    def prepare(self) -> DatasetInfo:
        """Load data, create splits, fit targets on train, build datasets, and return DatasetInfo."""
        if self._dataset_info is not None:
            return self._dataset_info

        split_frames = self._load_split_frames()
        if Stage.TRAIN not in split_frames or len(split_frames[Stage.TRAIN]) == 0:
            raise DataError(f"Dataset must contain a non-empty '{Stage.TRAIN}' split.")

        if self._max_samples is not None:
            split_frames = {
                name: cap_frame(frame, self._max_samples) for name, frame in split_frames.items() if len(frame) > 0
            }

        input_infos = {name: encoder.describe(name) for name, encoder in self._inputs.items()}
        train_frame = split_frames[Stage.TRAIN]
        target_infos = {name: encoder.fit(train_frame) for name, encoder in self._targets.items()}

        for split_name, frame in split_frames.items():
            if split_name != Stage.TRAIN:
                for encoder in self._targets.values():
                    if isinstance(encoder, SplitAwareTarget):
                        encoder.prepare_split(frame)

        image_mask_targets = _group_masks_by_image_input(self._inputs, self._targets)

        if self._sampler is not None:
            self._train_sampler = self._sampler.build(train_frame, self._targets)

        self._datasets = {
            split_name: TableDataset(
                frame,
                inputs=self._inputs,
                targets=self._targets,
                transforms=self._transforms_for_split(split_name, image_mask_targets),
                meta_columns=self._meta_columns,
            )
            for split_name, frame in split_frames.items()
            if len(frame) > 0
        }

        self._dataset_info = DatasetInfo(
            inputs=input_infos,
            targets=target_infos,
            split_sizes={name: len(frame) for name, frame in split_frames.items()},
        )
        return self._dataset_info

    def setup(self, stage: str | None = None) -> None:
        """Ensure dataset preparation has completed when invoked by Lightning Trainer."""
        self.prepare()

    def train_dataloader(self) -> DataLoader[Sample]:
        """Build the training DataLoader, applying custom sampler and `drop_last` when configured."""
        return self._make_loader(
            self._require_dataset(Stage.TRAIN),
            shuffle=self._train_sampler is None,
            sampler=self._train_sampler,
            drop_last=self._drop_last,
        )

    def val_dataloader(self) -> DataLoader[Sample]:
        """Build the validation DataLoader."""
        return self._make_loader(self._require_dataset(Stage.VAL), shuffle=False, drop_last=False)

    def test_dataloader(self) -> DataLoader[Sample]:
        """Build the test DataLoader."""
        return self._make_loader(self._require_dataset(Stage.TEST), shuffle=False, drop_last=False)

    def _load_split_frames(self) -> dict[str, pd.DataFrame]:
        loaded = self._source.load()
        if isinstance(loaded, Mapping):
            if self._split is not None:
                raise ConfigError(
                    "Conflicting configuration: pre-split DataSource cannot be combined with a SplitStrategy.",
                )
            return {str(name): frame.reset_index(drop=True) for name, frame in loaded.items()}

        if not isinstance(loaded, pd.DataFrame):
            raise DataError(f"Expected DataSource to return DataFrame or dict, got {type(loaded).__name__}.")
        if self._split is None:
            raise ConfigError("Single-table DataSource requires an explicit SplitStrategy.")

        split_indices = self._split.split(loaded)
        return {name: loaded.iloc[indices].reset_index(drop=True) for name, indices in split_indices.items()}

    def _transforms_for_split(
        self,
        split_name: str,
        image_mask_targets: Mapping[str, tuple[str, ...]],
    ) -> list[SampleTransform]:
        resolved: list[SampleTransform] = []
        for input_name, split_map in self._transforms.items():
            entry = split_map.get(split_name)
            if entry is None and split_name == Stage.TEST:
                entry = split_map.get(Stage.VAL)
            if entry is None:
                continue
            items: Sequence[SampleTransform] = entry if isinstance(entry, Sequence) else (entry,)
            mask_names = image_mask_targets.get(input_name, ())
            for transform in items:
                bind = getattr(transform, "bind", None)
                resolved.append(bind(input_name, mask_names) if callable(bind) else transform)
        return resolved

    def _require_dataset(self, split_name: str) -> TableDataset:
        self.prepare()
        dataset = self._datasets.get(split_name)
        if dataset is None:
            raise ConfigError(
                f"Split '{split_name}' is not available; available splits: {sorted(self._datasets)}.",
            )
        return dataset

    def _make_loader(
        self,
        dataset: TableDataset,
        *,
        shuffle: bool,
        drop_last: bool,
        sampler: Sampler[int] | None = None,
    ) -> DataLoader[Sample]:
        options = dict(self._loader_kwargs)
        num_workers = int(options.get("num_workers", 0))
        options["pin_memory"] = bool(options.get("pin_memory", False)) and torch.cuda.is_available()
        options["persistent_workers"] = bool(options.get("persistent_workers", False)) and num_workers > 0
        try:
            return DataLoader(
                dataset,
                batch_size=self._batch_size,
                shuffle=shuffle,
                sampler=sampler,
                drop_last=drop_last,
                collate_fn=collate_batch,
                **options,
            )
        except TypeError as exc:
            raise ConfigError(f"Invalid DataLoader option in loader_kwargs: {exc}") from exc
