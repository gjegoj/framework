"""Unit tests for TrainingData LightningDataModule adapter and DataLoader options."""

import pickle
import random
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from lightning.pytorch.overrides.distributed import UnrepeatedDistributedSampler
from torch.utils.data import Dataset, SequentialSampler

from mlfw.core import Batch, ConfigError, DataError, DatasetInfo, Sample, Stage
from mlfw.training import TrainingData
from mlfw.training.data import _default_worker_init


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
    assert isinstance(train_loader.worker_init_fn, partial)
    assert train_loader.worker_init_fn.func is _default_worker_init
    assert isinstance(val_loader.worker_init_fn, partial)
    assert val_loader.worker_init_fn.func is _default_worker_init
    assert pickle.loads(pickle.dumps(train_loader.worker_init_fn)).func is _default_worker_init
    assert train_loader.persistent_workers is False

    train_batches = list(train_loader)
    assert len(train_batches) == 2
    assert isinstance(train_batches[0], Batch)

    val_ids = torch.cat([batch.targets["y"] for batch in val_loader]).tolist()
    assert val_ids == [0, 1, 2]
    test_ids = torch.cat([batch.targets["y"] for batch in test_loader]).tolist()
    assert test_ids == [0, 1, 2]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for pinned memory allocation")
def test_training_data_pins_input_and_target_tensors() -> None:
    data = TrainingData(
        {Stage.TRAIN: _StubDataset(2)},
        info=_stub_info({Stage.TRAIN: 2}),
        batch_size=2,
        num_workers=0,
        pin_memory=True,
    )
    batch = next(iter(data.train_dataloader()))
    assert isinstance(batch, Batch)
    assert batch.inputs["x"].is_pinned()
    assert batch.targets["y"].is_pinned()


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


def test_training_data_default_worker_init_seeds_rngs_and_limits_cv2(monkeypatch: pytest.MonkeyPatch) -> None:
    data = TrainingData({Stage.TRAIN: _StubDataset(4)}, info=_stub_info({Stage.TRAIN: 4}), batch_size=2)
    data.trainer = SimpleNamespace(world_size=2, global_rank=0)  # type: ignore[assignment]
    init_rank0 = data.train_dataloader().worker_init_fn
    data.trainer = SimpleNamespace(world_size=2, global_rank=1)  # type: ignore[assignment]
    init_rank1 = data.train_dataloader().worker_init_fn
    assert init_rank0 is not None and init_rank1 is not None
    assert pickle.loads(pickle.dumps(init_rank0)).keywords == {"rank": 0}

    monkeypatch.setenv("PL_SEED_WORKERS", "1")
    with patch("mlfw.training.data.single_threaded_cv2") as limit_cv2:
        torch.manual_seed(123)
        init_rank0(0)
        sample_r0_w0 = (random.random(), float(np.random.rand()))

        torch.manual_seed(123)
        init_rank0(0)
        assert (random.random(), float(np.random.rand())) == sample_r0_w0

        torch.manual_seed(123)
        init_rank0(1)
        sample_r0_w1 = (random.random(), float(np.random.rand()))
        assert sample_r0_w1 != sample_r0_w0

        torch.manual_seed(123)
        init_rank1(0)
        sample_r1_w0 = (random.random(), float(np.random.rand()))
        assert sample_r1_w0 != sample_r0_w0
        assert limit_cv2.call_count == 4

    monkeypatch.setenv("PL_SEED_WORKERS", "0")
    random.seed(999)
    expected_py = random.random()
    random.seed(999)
    with patch("mlfw.training.data.single_threaded_cv2") as limit_cv2:
        init_rank0(0)
        assert random.random() == expected_py
        limit_cv2.assert_called_once_with(0)


def test_training_data_rejects_eval_split_smaller_than_world_size() -> None:
    data = TrainingData(
        {Stage.TRAIN: _StubDataset(8), Stage.VAL: _StubDataset(2)},
        info=_stub_info({Stage.TRAIN: 8, Stage.VAL: 2}),
        batch_size=2,
    )
    data.trainer = SimpleNamespace(world_size=4, global_rank=0)  # type: ignore[assignment]
    with pytest.raises(DataError, match="fewer than world_size=4"):
        data.val_dataloader()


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


@pytest.mark.parametrize(
    ("device", "expected_non_blocking"),
    [
        (torch.device("cuda", 0), True),
        (torch.device("cpu"), False),
        (torch.device("mps"), False),
    ],
)
def test_training_data_transfers_batch(
    monkeypatch: pytest.MonkeyPatch,
    device: torch.device,
    expected_non_blocking: bool,
) -> None:
    tensor_calls: list[tuple[torch.Tensor, torch.device, bool]] = []
    custom_calls: list[torch.device] = []

    def _record_to(
        self: torch.Tensor,
        target: torch.device,
        *,
        non_blocking: bool = False,
    ) -> torch.Tensor:
        tensor_calls.append((self, target, non_blocking))
        return self

    class _Tokens:
        def pin_memory(self) -> _Tokens:
            return self

        def to(self, target: torch.device) -> _Tokens:
            custom_calls.append(target)
            return self

    monkeypatch.setattr(torch.Tensor, "to", _record_to)

    img = torch.ones(2, 3)
    grouped = torch.zeros(2, 2, 3)
    target = torch.tensor([0, 1])
    meta_id = torch.tensor([10, 11])
    tokens = _Tokens()
    batch = Batch(
        inputs={"image": img, "grouped": {"views": grouped}, "tokens": tokens},
        targets={"label": target},
        meta={"id": meta_id},
        size=2,
    )
    data = TrainingData({Stage.TRAIN: _StubDataset(2)}, info=_stub_info({Stage.TRAIN: 2}))

    moved = data.transfer_batch_to_device(batch, device, 0)
    assert isinstance(moved, Batch)
    assert moved.meta is batch.meta
    assert moved.inputs["tokens"] is tokens
    assert custom_calls == [device]
    assert [(t.shape, dev, nb) for t, dev, nb in tensor_calls] == [
        (img.shape, device, expected_non_blocking),
        (grouped.shape, device, expected_non_blocking),
        (target.shape, device, expected_non_blocking),
    ]
    assert all(t is not meta_id for t, _dev, _nb in tensor_calls)

    tensor_calls.clear()
    plain_tensor = torch.ones(1)
    assert data.transfer_batch_to_device(plain_tensor, device, 0) is plain_tensor
    assert [(t, dev, nb) for t, dev, nb in tensor_calls] == [(plain_tensor, device, expected_non_blocking)]
