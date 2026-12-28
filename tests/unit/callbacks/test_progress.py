"""Unit tests for MetricHistory, render_metrics_table, and MetricsProgressBar."""

from __future__ import annotations

import io
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import lightning
import pytest
import torch
from lightning.pytorch.trainer.states import TrainerFn
from rich.console import Console
from rich.table import Table

from mlfw.callbacks import MetricsProgressBar
from mlfw.callbacks.progress import MetricHistory, render_metrics_table
from mlfw.core import ConfigError, Stage
from mlfw.pipeline import configure_logging, reset_logging


def test_metric_history_tracks_directions_deltas_best_and_loss_terms() -> None:
    history = MetricHistory({"cls/acc": True, "reg/mae": False, "id/verif": None})

    assert history.higher_is_better("loss") is False
    assert history.higher_is_better("cls/loss") is False
    assert history.higher_is_better("seg/loss/dice") is False
    assert history.higher_is_better("seg/loss_dice") is False
    assert history.higher_is_better("age/loss_hl_gauss") is False
    assert history.higher_is_better("cls/acc") is True
    assert history.higher_is_better("reg/mae") is False
    assert history.higher_is_better("id/verif") is None
    assert history.higher_is_better("cls/logit_scale") is None

    # Pass 0
    history.observe(Stage.VAL, "cls/acc", 0.50)
    history.observe(Stage.VAL, "reg/mae", 2.0)
    history.observe(Stage.VAL, "cls/logit_scale", 10.0)
    assert history.best[Stage.VAL, "cls/acc"] == 0.50
    assert history.best[Stage.VAL, "reg/mae"] == 2.0
    assert (Stage.VAL, "cls/logit_scale") not in history.best
    assert (Stage.VAL, "cls/acc") not in history.moves

    # Pass 1: acc improves, mae worsens
    history.observe(Stage.VAL, "cls/acc", 0.75)
    history.observe(Stage.VAL, "reg/mae", 2.5)
    assert history.moves[Stage.VAL, "cls/acc"] == pytest.approx(0.25)
    assert history.best[Stage.VAL, "cls/acc"] == 0.75
    assert history.best_moves[Stage.VAL, "cls/acc"] == pytest.approx(0.25)
    assert history.moves[Stage.VAL, "reg/mae"] == pytest.approx(0.5)
    assert history.best[Stage.VAL, "reg/mae"] == 2.0
    assert (Stage.VAL, "reg/mae") not in history.best_moves

    # Pass 2: an equal reading in a new pass clears both the current delta and best delta arrows.
    history.observe(Stage.VAL, "cls/acc", 0.75)
    assert (Stage.VAL, "cls/acc") not in history.moves
    assert (Stage.VAL, "cls/acc") not in history.best_moves

    # Non-finite reading does not corrupt best.
    history.observe(Stage.VAL, "reg/mae", float("nan"))
    assert history.best[Stage.VAL, "reg/mae"] == 2.0
    assert (Stage.VAL, "reg/mae") not in history.moves


def test_render_metrics_table_shows_only_active_stage_columns_and_puts_loss_first() -> None:
    history = MetricHistory({"cls/acc": True})
    assert render_metrics_table(history) is None

    history.observe(Stage.TRAIN, "cls/acc", 0.5)
    history.observe(Stage.TRAIN, "loss", 1.2)
    fit_table = render_metrics_table(history)
    assert fit_table is not None
    assert [col.header for col in fit_table.columns] == ["Metric", "Train", "Best (train)"]
    assert [str(cell) for cell in fit_table.columns[0]._cells] == ["loss", "cls/acc"]

    history.observe(Stage.TEST, "loss", 1.1)
    test_table = render_metrics_table(history)
    assert test_table is not None
    assert [col.header for col in test_table.columns] == ["Metric", "Train", "Best (train)", "Test"]


def test_metrics_progress_bar_observes_at_stage_boundaries_and_keeps_refresh_read_only() -> None:
    for bad_filters in ("", [], ["a", "a"], [123]):
        with pytest.raises(ConfigError, match=r"MetricsProgressBar\.metric_filters"):
            MetricsProgressBar(metric_filters=bad_filters)  # type: ignore[arg-type]

    with pytest.raises(ConfigError, match=r"MetricsProgressBar\.show_per_class"):
        MetricsProgressBar(show_per_class="yes")  # type: ignore[arg-type]

    bar = MetricsProgressBar(metric_filters=["loss", "acc"])
    pl_module = SimpleNamespace(
        metric_directions=lambda: {"cls/acc": True},
        class_metric_keys=lambda: {"val/cls/per_class_acc_0", "val/cls/per_class_acc_1"},
    )
    trainer = SimpleNamespace(
        sanity_checking=True,
        current_epoch=0,
        max_epochs=2,
        max_steps=-1,
        num_training_batches=2,
        state=SimpleNamespace(fn="validate"),
        lightning_module=pl_module,
        callback_metrics={
            "train/loss": torch.tensor(0.9),
            "val/loss": torch.tensor(0.5),
            "val/cls/acc": torch.tensor(0.9),
            "val/cls/per_class_acc_0": torch.tensor(1.0),
            "val/cls/f1": torch.tensor(0.8),
            "test/loss": torch.tensor(0.4),
            "lr/shared": torch.tensor(1e-3),
        },
    )
    t = cast(lightning.Trainer, trainer)
    m = cast(lightning.LightningModule, pl_module)
    bar._trainer = t
    assert bar.get_metrics(t, m) == {}

    # Sanity check and read-only refresh do not record measurements.
    bar.on_validation_end(t, m)
    bar.refresh()
    assert bar.history.current == {}

    # Real validation end records only Stage.VAL headline keys matching filters.
    trainer.sanity_checking = False
    bar.on_validation_end(t, m)
    assert set(bar.history.current) == {(Stage.VAL, "loss"), (Stage.VAL, "cls/acc")}

    # Next train epoch start collects the previous completed train epoch; test end collects Stage.TEST.
    trainer.current_epoch = 1
    bar.on_train_epoch_start(t, m)
    bar.on_test_end(t, m)
    assert (Stage.TRAIN, "loss") in bar.history.current
    assert (Stage.TEST, "loss") in bar.history.current

    # With show_per_class=True, matching per-class keys are included.
    bar_all = MetricsProgressBar(metric_filters="acc", show_per_class=True)
    bar_all._trainer = t
    bar_all.on_validation_end(t, m)
    assert (Stage.VAL, "cls/per_class_acc_0") in bar_all.history.current


def test_metrics_progress_bar_prints_table_once_per_epoch_and_at_eval_boundaries() -> None:
    class _RecordingConsole:
        def __init__(self) -> None:
            self.tables: list[Table] = []

        def print(self, obj: object) -> None:
            assert isinstance(obj, Table)
            self.tables.append(obj)

    bar = MetricsProgressBar()
    console = _RecordingConsole()
    bar._console = cast(Console, console)
    pl_module = SimpleNamespace(metric_directions=lambda: {"cls/acc": True}, class_metric_keys=set)
    trainer = SimpleNamespace(
        sanity_checking=True,
        current_epoch=0,
        max_epochs=2,
        max_steps=-1,
        num_training_batches=2,
        state=SimpleNamespace(fn=TrainerFn.FITTING),
        lightning_module=pl_module,
        callback_metrics={
            "train/loss": torch.tensor(0.9),
            "val/loss": torch.tensor(0.5),
            "val/cls/acc": torch.tensor(0.9),
            "test/loss": torch.tensor(0.4),
        },
    )
    t = cast(lightning.Trainer, trainer)
    m = cast(lightning.LightningModule, pl_module)
    bar._trainer = t

    # Sanity checks and bar refreshes emit no tables.
    bar.on_validation_end(t, m)
    bar.refresh()
    assert not console.tables

    # During fit, validation hides the train bar, records val without printing; epoch start prints Train + Val once.
    updates: list[tuple[object, bool | None]] = []
    fake_progress = SimpleNamespace(
        console=console,
        update=lambda task_id, **kwargs: updates.append((task_id, kwargs.get("visible"))),
        reset=lambda *args, **kwargs: None,
        refresh=lambda: None,
    )
    trainer.sanity_checking = False
    bar.progress = fake_progress  # type: ignore[assignment]
    bar.train_progress_bar_id = 7  # type: ignore[assignment]
    bar.on_validation_start(t, m)
    assert updates == [(7, False)]
    bar.progress = None
    bar.train_progress_bar_id = None
    bar.on_validation_end(t, m)
    assert not console.tables
    trainer.current_epoch = 1
    bar.on_train_epoch_start(t, m)
    assert len(console.tables) == 1
    assert [col.header for col in console.tables[0].columns] == ["Metric", "Train", "Best (train)", "Val", "Best (val)"]

    # Final epoch prints on train end (Lightning increments current_epoch before calling on_train_end).
    trainer.current_epoch = 2
    bar.on_train_end(t, m)
    assert len(console.tables) == 2
    bar.on_test_end(t, m)
    assert len(console.tables) == 3
    assert "Test" in [col.header for col in console.tables[2].columns]

    # Standalone validation prints once.
    trainer.state.fn = TrainerFn.VALIDATING
    bar.on_validation_end(t, m)
    assert len(console.tables) == 4

    # Disabled bar prints nothing.
    bar.disable()
    bar.on_train_end(t, m)
    bar.on_test_end(t, m)
    bar.on_validation_end(t, m)
    assert len(console.tables) == 4


def test_metrics_progress_bar_routes_table_through_unified_logger(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    buffer = io.StringIO()
    console = Console(file=buffer, width=120, no_color=True)
    monkeypatch.setattr("mlfw.pipeline.logging.get_console", lambda: console)
    log_file = tmp_path / "run.log"
    bar = MetricsProgressBar()
    pl_module = SimpleNamespace(metric_directions=lambda: {"cls/acc": True}, class_metric_keys=set)
    trainer = SimpleNamespace(
        sanity_checking=False,
        current_epoch=1,
        max_epochs=2,
        max_steps=-1,
        num_training_batches=2,
        state=SimpleNamespace(fn=TrainerFn.FITTING),
        lightning_module=pl_module,
        callback_metrics={"train/loss": torch.tensor(0.9), "val/cls/acc": torch.tensor(0.8)},
    )
    t = cast(lightning.Trainer, trainer)
    m = cast(lightning.LightningModule, pl_module)
    bar._trainer = t

    try:
        configure_logging("INFO", log_file=log_file)
        bar.on_validation_end(t, m)
        bar.on_train_epoch_start(t, m)
        for handler in logging.getLogger().handlers:
            handler.flush()
    finally:
        reset_logging()

    file_out = log_file.read_text(encoding="utf-8")
    console_out = buffer.getvalue()
    assert "cls/acc" in console_out and "0.8000" in console_out
    assert "cls/acc" in file_out and "0.8000" in file_out
    assert "\x1b[" not in file_out


@pytest.mark.parametrize("show_per_class", [False, True])
def test_metrics_progress_bar_hides_source_keys_regardless_of_show_per_class(show_per_class: bool) -> None:
    def hidden_metric_keys(*, show_per_class: bool = False) -> set[str]:
        hidden = {"test/source/clinic/cls/acc", "test/source/web/cls/acc"}
        if not show_per_class:
            hidden.add("test/cls/per_class_acc_0")
        return hidden

    bar = MetricsProgressBar(show_per_class=show_per_class)
    pl_module = SimpleNamespace(
        metric_directions=lambda: {"cls/acc": True},
        hidden_metric_keys=hidden_metric_keys,
    )
    trainer = SimpleNamespace(
        sanity_checking=False,
        current_epoch=0,
        max_epochs=1,
        max_steps=-1,
        num_training_batches=1,
        state=SimpleNamespace(fn=TrainerFn.TESTING),
        lightning_module=pl_module,
        callback_metrics={
            "test/cls/acc": torch.tensor(0.9),
            "test/cls/per_class_acc_0": torch.tensor(0.8),
            "test/source/clinic/cls/acc": torch.tensor(0.85),
            "test/source/web/cls/acc": torch.tensor(0.95),
        },
    )
    t = cast(lightning.Trainer, trainer)
    m = cast(lightning.LightningModule, pl_module)
    bar._trainer = t
    bar.on_test_end(t, m)

    assert (Stage.TEST, "cls/acc") in bar.history.current
    assert (Stage.TEST, "source/clinic/cls/acc") not in bar.history.current
    assert (Stage.TEST, "source/web/cls/acc") not in bar.history.current
    assert ((Stage.TEST, "cls/per_class_acc_0") in bar.history.current) is show_per_class
