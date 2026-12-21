"""Unit tests for MetricHistory, render_metrics_table, and MetricsProgressBar."""

from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import lightning
import pytest
import torch

from mlfw.callbacks import MetricsProgressBar
from mlfw.callbacks.progress import MetricHistory, render_metrics_table
from mlfw.core import ConfigError, Stage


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
