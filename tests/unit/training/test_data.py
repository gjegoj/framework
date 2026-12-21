"""Unit tests for TrainingData LightningDataModule adapter and DataLoader options."""

from types import SimpleNamespace

import pytest
import torch
from lightning.pytorch.overrides.distributed import UnrepeatedDistributedSampler
from torch.utils.data import Dataset, SequentialSampler

from mlfw.core import Batch, ConfigError, DataError, DatasetInfo, Sample, Stage
from mlfw.data import single_threaded_cv2
from mlfw.training import TrainingData


class _StubDataset(Dataset[Sample]):
    def __init__(self, size: int) -> None:
        self._size = size

    def __len__(self) -> int:
        return self._size

    def __getitem__(self, index: int) -> Sample:
        return Sample(inputs={"x": torch.tensor([float(index)])}, targets={"y": torch.tensor(index)})


def _stub_info(split_sizes: dict[str, int]) -> DatasetInfo:
    return DatasetInfo(inputs={}, targets={}, split_sizes=split_sizes)


def test_training_data_serves_batches_and_enforces_stage_loader_policies() -> None:
    datasets: dict[str, Dataset[Sample]] = {
        Stage.TRAIN: _StubDataset(5),
        Stage.VAL: _StubDataset(3),
        Stage.TEST: _StubDataset(3),
    }
    data = TrainingData(
        datasets,
        info=_stub_info({Stage.TRAIN: 5, Stage.VAL: 3, Stage.TEST: 3}),
        batch_size=2,
        drop_last=True,
        num_workers=0,
        persistent_workers=True,
    )

    train_loader = data.train_dataloader()
    val_loader = data.val_dataloader()
    test_loader = data.test_dataloader()

    assert train_loader.drop_last is True
    assert val_loader.drop_last is False
    assert test_loader.drop_last is False
    assert train_loader.worker_init_fn is single_threaded_cv2
    assert val_loader.worker_init_fn is single_threaded_cv2
    assert train_loader.persistent_workers is False

    train_batches = list(train_loader)
    assert len(train_batches) == 2
    assert isinstance(train_batches[0], Batch)

    val_ids = torch.cat([batch.targets["y"] for batch in val_loader]).tolist()
    assert val_ids == [0, 1, 2]
    test_ids = torch.cat([batch.targets["y"] for batch in test_loader]).tolist()
    assert test_ids == [0, 1, 2]


def test_training_data_uses_custom_train_sampler_and_custom_worker_init_fn() -> None:
    train_ds = _StubDataset(4)
    sampler = SequentialSampler(train_ds)

    def custom_init(worker_id: int) -> None:
        del worker_id

    data = TrainingData(
        {Stage.TRAIN: train_ds},
        info=_stub_info({Stage.TRAIN: 4}),
        train_sampler=sampler,
        batch_size=4,
        worker_init_fn=custom_init,
    )
    loader = data.train_dataloader()
    assert loader.sampler is sampler
    assert loader.worker_init_fn is custom_init


def test_training_data_attaches_unrepeated_distributed_sampler_on_multi_gpu_eval() -> None:
    datasets: dict[str, Dataset[Sample]] = {
        Stage.TRAIN: _StubDataset(5),
        Stage.VAL: _StubDataset(5),
        Stage.TEST: _StubDataset(5),
    }
    data = TrainingData(datasets, info=_stub_info({Stage.TRAIN: 5, Stage.VAL: 5, Stage.TEST: 5}), batch_size=2)

    data.trainer = SimpleNamespace(world_size=2, global_rank=0)  # type: ignore[assignment]
    val_rank0 = data.val_dataloader()
    assert isinstance(val_rank0.sampler, UnrepeatedDistributedSampler)
    rank0_ids = list(val_rank0.sampler)

    data.trainer = SimpleNamespace(world_size=2, global_rank=1)  # type: ignore[assignment]
    val_rank1 = data.val_dataloader()
    assert isinstance(val_rank1.sampler, UnrepeatedDistributedSampler)
    rank1_ids = list(val_rank1.sampler)

    assert sorted(rank0_ids + rank1_ids) == [0, 1, 2, 3, 4]


def test_training_data_rejects_string_drop_last() -> None:
    data = TrainingData({Stage.TRAIN: _StubDataset(3)}, info=_stub_info({Stage.TRAIN: 3}), drop_last="false")
    with pytest.raises(ConfigError, match="drop_last"):
        data.train_dataloader()


def test_training_data_refuses_missing_split_and_invalid_loader_kwargs() -> None:
    data = TrainingData(
        {Stage.TRAIN: _StubDataset(4)},
        info=_stub_info({Stage.TRAIN: 4}),
        num_workers=0,
        prefetch_factor=2,
    )
    with pytest.raises(ConfigError, match="Split 'val' is not available"):
        data.val_dataloader()
    with pytest.raises(ConfigError, match="Invalid DataLoader option"):
        data.train_dataloader()


def test_training_data_applies_batch_transform_only_during_training_until_cutoff(
    caplog: pytest.LogCaptureFixture,
) -> None:
    calls: list[int] = []

    def _scale(batch: Batch) -> Batch:
        calls.append(len(calls))
        return Batch(
            inputs={"x": batch.inputs["x"] * 2.0},
            size=batch.size,
            targets=batch.targets,
            meta=batch.meta,
        )

    data = TrainingData(
        {Stage.TRAIN: _StubDataset(4)},
        info=_stub_info({Stage.TRAIN: 4}),
        batch_transform=_scale,
        batch_transform_until_epoch=2,
    )
    batch = Batch(inputs={"x": torch.tensor([[1.0], [2.0]])}, size=2, targets={"y": torch.tensor([0, 1])})

    # No trainer attached -> untouched.
    assert data.on_after_batch_transfer(batch, 0) is batch

    # Non-training stage -> untouched.
    data.trainer = SimpleNamespace(training=False, current_epoch=0)  # type: ignore[assignment]
    assert data.on_after_batch_transfer(batch, 0) is batch
    assert calls == []

    # Training epochs 0 and 1 -> applied.
    with caplog.at_level("INFO"):
        data.setup("fit")
        for epoch in (0, 1):
            data.trainer = SimpleNamespace(training=True, current_epoch=epoch)  # type: ignore[assignment]
            out = data.on_after_batch_transfer(batch, 0)
            torch.testing.assert_close(out.inputs["x"], torch.tensor([[2.0], [4.0]]))
        assert len(calls) == 2

        # Epoch 2+ -> disabled and logged once.
        data.trainer = SimpleNamespace(training=True, current_epoch=2)  # type: ignore[assignment]
        assert data.on_after_batch_transfer(batch, 0) is batch
        assert data.on_after_batch_transfer(batch, 0) is batch
        assert len(calls) == 2

    stop_messages = [record.message for record in caplog.records if "disabled at epoch 2" in record.message]
    assert len(stop_messages) == 1


def test_training_data_rejects_non_batch_transform_output() -> None:
    data = TrainingData(
        {Stage.TRAIN: _StubDataset(2)},
        info=_stub_info({Stage.TRAIN: 2}),
        batch_transform=lambda _batch: "not-a-batch",  # type: ignore[arg-type, return-value]
    )
    data.trainer = SimpleNamespace(training=True, current_epoch=0)  # type: ignore[assignment]
    batch = Batch(inputs={"x": torch.tensor([[1.0], [2.0]])}, size=2, targets={"y": torch.tensor([0, 1])})
    with pytest.raises(DataError, match="Batch transform must return Batch"):
        data.on_after_batch_transfer(batch, 0)
