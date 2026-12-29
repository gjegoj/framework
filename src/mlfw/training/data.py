"""Thin LightningDataModule adapter serving per-stage DataLoaders from prepared datasets."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Mapping, Sized
from dataclasses import replace
from functools import partial
from typing import Any

import lightning
import torch
from lightning.fabric.utilities.seed import pl_worker_init_function
from lightning.pytorch.overrides.distributed import UnrepeatedDistributedSampler
from lightning.pytorch.trainer.states import TrainerFn
from torch.utils.data import DataLoader, Dataset, Sampler

from mlfw.core import Batch, BatchTransform, ConfigError, DataError, DatasetInfo, Sample, Stage
from mlfw.data import SOURCE_COLUMN, collate_batch, single_threaded_cv2

log = logging.getLogger(__name__)


def _default_worker_init(worker_id: int, *, rank: int | None = None) -> None:
    """Seed worker RNGs when Lightning enabled worker seeding, then disable OpenCV thread oversubscription."""
    if int(os.environ.get("PL_SEED_WORKERS", "0")):
        pl_worker_init_function(worker_id, rank=rank)
    single_threaded_cv2(worker_id)


class TrainingData(lightning.LightningDataModule):
    """Serves train/val/test PyTorch DataLoaders from already-prepared split datasets."""

    def __init__(
        self,
        datasets: Mapping[str, Dataset[Sample]],
        *,
        info: DatasetInfo,
        train_sampler: Sampler[int] | None = None,
        batch_transform: BatchTransform | None = None,
        batch_transform_until_epoch: int | None = None,
        collate_fn: Callable[[list[Sample]], Any] = collate_batch,
        **loader_kwargs: Any,
    ) -> None:
        super().__init__()
        self.dataset_info = info
        self._datasets = dict(datasets)
        self._train_sampler = train_sampler
        self._batch_transform = batch_transform
        self._batch_transform_until_epoch = batch_transform_until_epoch
        self._logged_batch_transform_stop = False
        self._collate_fn = collate_fn

        options = dict(loader_kwargs)
        self._drop_last = options.pop("drop_last", False)
        self._worker_init_fn: Callable[[int], None] | None = options.pop("worker_init_fn", None)
        if options.get("pin_memory") and not torch.cuda.is_available():
            options["pin_memory"] = False
        if options.get("persistent_workers") and not options.get("num_workers", 0):
            options["persistent_workers"] = False
        self._loader_kwargs = options

    def setup(self, stage: str) -> None:
        """Reset per-fit logging state and announce any configured training batch transform."""
        if stage != TrainerFn.FITTING or self._batch_transform is None:
            return
        self._logged_batch_transform_stop = False
        name = getattr(self._batch_transform, "__name__", type(self._batch_transform).__name__)
        if self._batch_transform_until_epoch is None:
            log.info("Batch transform %s active for full training.", name)
        else:
            log.info("Batch transform %s active until epoch %d.", name, self._batch_transform_until_epoch)

    def transfer_batch_to_device(self, batch: Any, device: torch.device, dataloader_idx: int) -> Any:
        """Delegate input and target transfers to Lightning while leaving host metadata untouched."""
        if not isinstance(batch, Batch):
            return super().transfer_batch_to_device(batch, device, dataloader_idx)
        inputs, targets = super().transfer_batch_to_device((batch.inputs, batch.targets), device, dataloader_idx)
        return replace(batch, inputs=inputs, targets=targets)

    def on_after_batch_transfer(self, batch: Any, dataloader_idx: int) -> Any:
        """Apply the optional training batch transform after device transfer."""
        del dataloader_idx
        if (
            self._batch_transform is None
            or not isinstance(batch, Batch)
            or self.trainer is None
            or not self.trainer.training
        ):
            return batch
        if (
            self._batch_transform_until_epoch is not None
            and self.trainer.current_epoch >= self._batch_transform_until_epoch
        ):
            if not self._logged_batch_transform_stop:
                self._logged_batch_transform_stop = True
                log.info("Batch transform disabled at epoch %d.", self.trainer.current_epoch)
            return batch
        transformed = self._batch_transform(batch)
        if not isinstance(transformed, Batch):
            raise DataError(f"Batch transform must return Batch, got {type(transformed).__name__}.")
        return transformed

    def split_sources(self, stage: Stage) -> tuple[str, ...]:
        """Return ordered unique ``_source`` names present in ``stage`` (including single-source splits)."""
        dataset = self._datasets.get(stage)
        source_names = getattr(dataset, "source_names", None)
        if isinstance(source_names, tuple):
            return source_names
        columns = getattr(dataset, "columns", None)
        if not isinstance(columns, Mapping):
            return ()
        raw_sources = columns.get(SOURCE_COLUMN)
        if raw_sources is None:
            return ()
        return tuple(dict.fromkeys(str(item) for item in raw_sources))

    def example_inputs(self) -> Mapping[str, Any]:
        """Get a single collated example (preferring deterministic val transforms) without starting workers."""
        dataset = self._datasets.get(Stage.VAL) or self._datasets[Stage.TRAIN]
        batch: Batch = self._collate_fn([dataset[0]])
        return batch.inputs

    def train_dataloader(self) -> DataLoader[Sample]:
        """Build the training DataLoader, shuffling unless a custom sampler is attached."""
        return self._make_loader(Stage.TRAIN, shuffle=self._train_sampler is None, drop_last=self._drop_last)

    def val_dataloader(self) -> DataLoader[Sample]:
        """Build the validation DataLoader with non-duplicating distributed sampling."""
        return self._make_loader(Stage.VAL, shuffle=False, drop_last=False)

    def test_dataloader(self) -> DataLoader[Sample]:
        """Build the test DataLoader with non-duplicating distributed sampling."""
        return self._make_loader(Stage.TEST, shuffle=False, drop_last=False)

    def _make_loader(self, stage: Stage, *, shuffle: bool, drop_last: bool) -> DataLoader[Sample]:
        dataset = self._datasets.get(stage)
        if dataset is None:
            raise ConfigError(f"Split '{stage}' is not available; available splits: {sorted(self._datasets)}.")
        effective_sampler = self._train_sampler if stage is Stage.TRAIN else self._eval_sampler(stage, dataset)
        worker_init_fn = self._worker_init_fn
        if worker_init_fn is None:
            rank = self.trainer.global_rank if self.trainer is not None else None
            worker_init_fn = partial(_default_worker_init, rank=rank)
        try:
            return DataLoader(
                dataset,
                shuffle=shuffle,
                sampler=effective_sampler,
                drop_last=drop_last,
                collate_fn=self._collate_fn,
                worker_init_fn=worker_init_fn,
                **self._loader_kwargs,
            )
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"Invalid DataLoader option: {exc}") from exc

    def _eval_sampler(self, stage: Stage, dataset: Dataset[Sample]) -> Sampler[int] | None:
        """Prevent Lightning's default DistributedSampler from duplicating tail rows during eval."""
        if self.trainer is None or self.trainer.world_size <= 1:
            return None
        if isinstance(dataset, Sized) and 0 < len(dataset) < self.trainer.world_size:
            raise DataError(
                f"Split '{stage}' has {len(dataset)} sample(s), fewer than world_size={self.trainer.world_size}. "
                "Use a larger split or fewer devices for non-duplicating distributed evaluation."
            )
        return UnrepeatedDistributedSampler(
            dataset,
            num_replicas=self.trainer.world_size,
            rank=self.trainer.global_rank,
            shuffle=False,
        )
