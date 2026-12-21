"""Unit tests for the Anneal callback (math, validation, train-only isolation, and stateless resume)."""

from __future__ import annotations

import math
from pathlib import Path

import lightning
import pytest
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from mlfw.callbacks import Anneal
from mlfw.callbacks.anneal import scheduled_value
from mlfw.core import ConfigError


class _ScalarStateModule(lightning.LightningModule):
    """Minimal LightningModule recording two scalar floats across train, mid-epoch val, and test."""

    def __init__(self, *, gamma: float = 2.0, weight: float = 1.0) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.zeros(1))
        self.gamma = gamma
        self.weight = weight
        self.train_gamma: list[float] = []
        self.train_weight: list[float] = []
        self.val_gamma: list[float] = []
        self.val_weight: list[float] = []
        self.test_gamma: list[float] = []
        self.test_weight: list[float] = []

    def training_step(self, batch: tuple[torch.Tensor], batch_idx: int) -> torch.Tensor:
        del batch, batch_idx
        self.train_gamma.append(self.gamma)
        self.train_weight.append(self.weight)
        return (self.w - 1.0).pow(2).sum()

    def validation_step(self, batch: tuple[torch.Tensor], batch_idx: int) -> None:
        del batch, batch_idx
        if self.trainer.sanity_checking:
            return
        self.val_gamma.append(self.gamma)
        self.val_weight.append(self.weight)
        self.log("val/loss", float((self.w - 1.0).pow(2).sum().item()) * self.weight, on_step=False, on_epoch=True)

    def test_step(self, batch: tuple[torch.Tensor], batch_idx: int) -> None:
        del batch, batch_idx
        self.test_gamma.append(self.gamma)
        self.test_weight.append(self.weight)

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.SGD(self.parameters(), lr=0.1)


def _loader(steps: int = 1) -> DataLoader[tuple[torch.Tensor, ...]]:
    return DataLoader(TensorDataset(torch.zeros(steps, 1)), batch_size=1, shuffle=False)


def _attach_attr(callback: Anneal, module: object, attr: str) -> Anneal:
    callback.attach_target(lambda: float(getattr(module, attr)), lambda value: setattr(module, attr, value))
    return callback


def test_scheduled_value_supports_linear_cosine_delay_plateau_and_single_epoch() -> None:
    assert [scheduled_value(e, 0, 4, start=0.0, end=1.0, schedule="linear") for e in range(6)] == [
        pytest.approx(0.0),
        pytest.approx(0.25),
        pytest.approx(0.5),
        pytest.approx(0.75),
        pytest.approx(1.0),
        pytest.approx(1.0),
    ]

    assert [scheduled_value(e, 2, 6, start=0.2, end=1.0, schedule="linear") for e in range(8)] == [
        pytest.approx(0.2),
        pytest.approx(0.2),
        pytest.approx(0.2),
        pytest.approx(0.4),
        pytest.approx(0.6),
        pytest.approx(0.8),
        pytest.approx(1.0),
        pytest.approx(1.0),
    ]

    assert scheduled_value(1, 0, 4, start=0.0, end=2.0, schedule="cosine") == pytest.approx(
        2.0 * 0.5 * (1.0 - math.cos(math.pi * 0.25)),
    )
    assert scheduled_value(2, 0, 4, start=0.0, end=2.0, schedule="cosine") == pytest.approx(1.0)
    assert scheduled_value(4, 0, 4, start=0.0, end=2.0, schedule="cosine") == pytest.approx(2.0)
    assert scheduled_value(0, 0, 0, start=0.25, end=1.0, schedule="linear") == pytest.approx(0.25)


def test_anneal_validates_constructor_arguments_and_epoch_ranges() -> None:
    cb = Anneal("cls", "gamma", start=0.0, end=2.0, schedule="cosine", after=1, until=4)
    assert cb.task == "cls"
    assert cb.parameter == "gamma"
    assert cb.resolve_epoch_range(10) == (1, 4)

    assert Anneal("cls", "gamma", start=0.0, end=2.0).resolve_epoch_range(5) == (0, 4)
    assert Anneal("cls", "gamma", start=0.0, end=2.0, after=0.2, until=0.6).resolve_epoch_range(10) == (2, 6)
    assert Anneal("cls", "gamma", start=0.0, end=2.0).resolve_epoch_range(1) == (0, 0)

    for bad_task in ("", "  ", 123):
        with pytest.raises(ConfigError, match=r"Anneal\.task"):
            Anneal(bad_task, "gamma", start=0.0, end=1.0)  # type: ignore[arg-type]

    for bad_param in ("", "  ", "_gamma", "a._b", "a.b.c", ".gamma", "focal.", 42):
        with pytest.raises(ConfigError, match=r"Anneal\.parameter"):
            Anneal("cls", bad_param, start=0.0, end=1.0)  # type: ignore[arg-type]

    with pytest.raises(ConfigError, match=r"Anneal\.schedule"):
        Anneal("cls", "gamma", start=0.0, end=1.0, schedule="exp")  # type: ignore[arg-type]

    for bad_num in (True, float("nan"), float("inf"), "1.0"):
        with pytest.raises(ConfigError, match=r"Anneal\.start"):
            Anneal("cls", "gamma", start=bad_num, end=1.0)  # type: ignore[arg-type]
        with pytest.raises(ConfigError, match=r"Anneal\.end"):
            Anneal("cls", "gamma", start=0.0, end=bad_num)  # type: ignore[arg-type]

    with pytest.raises(ConfigError, match=r"ramp end epoch \(2\) must be greater than start epoch \(2\)"):
        Anneal("cls", "gamma", start=0.0, end=1.0, after=2, until=2).resolve_epoch_range(10)
    with pytest.raises(ConfigError, match=r"ramp end epoch \(1\) must be greater than start epoch \(3\)"):
        Anneal("cls", "gamma", start=0.0, end=1.0, after=3, until=1).resolve_epoch_range(10)
    with pytest.raises(ConfigError, match=r"requires finite training\.max_epochs >= 1"):
        Anneal("cls", "gamma", start=0.0, end=1.0).resolve_epoch_range(None)


def test_anneal_fails_fast_when_fit_starts_without_attached_target() -> None:
    module = _ScalarStateModule()
    trainer = lightning.Trainer(
        max_epochs=2,
        accelerator="cpu",
        callbacks=[Anneal("cls", "gamma", start=0.0, end=2.0)],
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    with pytest.raises(ConfigError, match=r"not attached"):
        trainer.fit(module, train_dataloaders=_loader(1), val_dataloaders=_loader(1))


def test_anneal_applies_only_during_training_and_keeps_validation_and_test_at_base_values(tmp_path: Path) -> None:
    module = _ScalarStateModule(gamma=2.0, weight=1.0)
    ckpt = ModelCheckpoint(dirpath=tmp_path, filename="best", monitor="val/loss", mode="min")
    trainer = lightning.Trainer(
        max_epochs=3,
        accelerator="cpu",
        val_check_interval=1,
        callbacks=[
            _attach_attr(Anneal("cls", "gamma", start=0.0, end=2.0), module, "gamma"),
            _attach_attr(Anneal("cls", "weight", start=0.0, end=1.0), module, "weight"),
            ckpt,
        ],
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(module, train_dataloaders=_loader(2), val_dataloaders=_loader(1))

    # Each epoch has 2 train batches -> annealed values stay active after mid-epoch validation.
    assert module.train_gamma == [
        pytest.approx(0.0),
        pytest.approx(0.0),
        pytest.approx(1.0),
        pytest.approx(1.0),
        pytest.approx(2.0),
        pytest.approx(2.0),
    ]
    assert module.train_weight == [
        pytest.approx(0.0),
        pytest.approx(0.0),
        pytest.approx(0.5),
        pytest.approx(0.5),
        pytest.approx(1.0),
        pytest.approx(1.0),
    ]
    # Every validation pass (6 total) sees base values, keeping val/loss comparable across epochs.
    assert len(module.val_gamma) == 6
    assert module.val_gamma == [pytest.approx(2.0)] * 6
    assert module.val_weight == [pytest.approx(1.0)] * 6

    # After fit, base values are restored; standalone test evaluates with the exact same base objective.
    trainer.test(module, dataloaders=_loader(1), ckpt_path="best", verbose=False)
    assert module.test_gamma == [pytest.approx(2.0)]
    assert module.test_weight == [pytest.approx(1.0)]


def test_anneal_logs_schedule_and_resumes_statelessly(tmp_path: Path) -> None:
    uninterrupted = _ScalarStateModule(gamma=2.0, weight=1.0)
    trainer_full = lightning.Trainer(
        max_epochs=4,
        accelerator="cpu",
        callbacks=[
            _attach_attr(Anneal("cls", "gamma", start=0.0, end=3.0), uninterrupted, "gamma"),
            _attach_attr(Anneal("cls", "weight", start=0.5, end=1.5, after=1), uninterrupted, "weight"),
        ],
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer_full.fit(uninterrupted, train_dataloaders=_loader(1), val_dataloaders=_loader(1))
    assert uninterrupted.train_gamma == [
        pytest.approx(0.0),
        pytest.approx(1.0),
        pytest.approx(2.0),
        pytest.approx(3.0),
    ]
    assert uninterrupted.train_weight == [
        pytest.approx(0.5),
        pytest.approx(0.5),
        pytest.approx(1.0),
        pytest.approx(1.5),
    ]
    assert float(trainer_full.callback_metrics["schedule/cls/gamma"]) == pytest.approx(3.0)
    assert float(trainer_full.callback_metrics["schedule/cls/weight"]) == pytest.approx(1.5)

    part1 = _ScalarStateModule(gamma=2.0, weight=1.0)
    ckpt = ModelCheckpoint(dirpath=tmp_path, save_last=True)
    lightning.Trainer(
        max_epochs=2,
        accelerator="cpu",
        callbacks=[_attach_attr(Anneal("cls", "gamma", start=0.0, end=3.0, until=3), part1, "gamma"), ckpt],
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    ).fit(part1, train_dataloaders=_loader(1), val_dataloaders=_loader(1))

    part2 = _ScalarStateModule(gamma=2.0, weight=1.0)
    lightning.Trainer(
        max_epochs=4,
        accelerator="cpu",
        callbacks=[_attach_attr(Anneal("cls", "gamma", start=0.0, end=3.0, until=3), part2, "gamma")],
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    ).fit(part2, train_dataloaders=_loader(1), val_dataloaders=_loader(1), ckpt_path=ckpt.last_model_path)

    assert part1.train_gamma + part2.train_gamma == uninterrupted.train_gamma
