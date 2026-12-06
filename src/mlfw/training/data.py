"""Thin LightningDataModule adapter serving per-stage DataLoaders from prepared datasets."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import lightning
import torch
from lightning.pytorch.overrides.distributed import UnrepeatedDistributedSampler
from torch.utils.data import DataLoader, Dataset, Sampler

from mlfw.core import Batch, ConfigError, DatasetInfo, Sample, Stage
from mlfw.data import collate_batch, single_threaded_cv2


class TrainingData(lightning.LightningDataModule):
    """Serves train/val/test PyTorch DataLoaders from already-prepared split datasets."""

    def __init__(
        self,
        datasets: Mapping[str, Dataset[Sample]],
        *,
        info: DatasetInfo,
        train_sampler: Sampler[int] | None = None,
        collate_fn: Callable[[list[Sample]], Any] = collate_batch,
        **loader_kwargs: Any,
    ) -> None:
        super().__init__()
        self.dataset_info = info
        self._datasets = dict(datasets)
        self._train_sampler = train_sampler
        self._collate_fn = collate_fn

        options = dict(loader_kwargs)
        self._drop_last = bool(options.pop("drop_last", False))
        options.setdefault("worker_init_fn", single_threaded_cv2)
        if options.get("pin_memory") and not torch.cuda.is_available():
            options["pin_memory"] = False
        if options.get("persistent_workers") and not options.get("num_workers", 0):
            options["persistent_workers"] = False
        self._loader_kwargs = options

    def example_inputs(self) -> Mapping[str, Any]:
        """Get a single collated example (preferring deterministic val transforms) without starting workers."""
        dataset = self._datasets.get(Stage.VAL) or self._datasets[Stage.TRAIN]
        batch: Batch = self._collate_fn([dataset[0]])
        return batch.inputs

    def train_dataloader(self) -> DataLoader[Sample]:
        """Build the training DataLoader, shuffling unless a custom sampler is attached."""
        return self._make_loader(
            Stage.TRAIN,
            shuffle=self._train_sampler is None,
            sampler=self._train_sampler,
            drop_last=self._drop_last,
        )

    def val_dataloader(self) -> DataLoader[Sample]:
        """Build the validation DataLoader with non-duplicating distributed sampling."""
        return self._make_loader(Stage.VAL, shuffle=False, drop_last=False)

    def test_dataloader(self) -> DataLoader[Sample]:
        """Build the test DataLoader with non-duplicating distributed sampling."""
        return self._make_loader(Stage.TEST, shuffle=False, drop_last=False)

    def _make_loader(
        self,
        stage: Stage,
        *,
        shuffle: bool,
        drop_last: bool,
        sampler: Sampler[int] | None = None,
    ) -> DataLoader[Sample]:
        dataset = self._datasets.get(stage)
        if dataset is None:
            raise ConfigError(f"Split '{stage}' is not available; available splits: {sorted(self._datasets)}.")
        effective_sampler = sampler if stage is Stage.TRAIN else self._eval_sampler(dataset)
        try:
            return DataLoader(
                dataset,
                shuffle=shuffle,
                sampler=effective_sampler,
                drop_last=drop_last,
                collate_fn=self._collate_fn,
                **self._loader_kwargs,
            )
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"Invalid DataLoader option: {exc}") from exc

    def _eval_sampler(self, dataset: Dataset[Sample]) -> Sampler[int] | None:
        """Prevent Lightning's default DistributedSampler from duplicating tail rows during eval."""
        trainer = getattr(self, "trainer", None)
        if trainer is None or trainer.world_size <= 1:
            return None
        return UnrepeatedDistributedSampler(
            dataset,
            num_replicas=trainer.world_size,
            rank=trainer.global_rank,
            shuffle=False,
        )
