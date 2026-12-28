"""Rich progress bar with a live per-stage metrics table underneath."""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from typing import Any, override

import lightning
from lightning.pytorch.callbacks import RichProgressBar
from lightning.pytorch.trainer.states import TrainerFn
from rich.table import Table
from rich.text import Text

from mlfw.callbacks.registry import callback_registry
from mlfw.core import ConfigError, Stage, normalize_input_names

log = logging.getLogger(__name__)

_COLUMNS: tuple[tuple[Stage, bool], ...] = (
    (Stage.TRAIN, False),
    (Stage.TRAIN, True),
    (Stage.VAL, False),
    (Stage.VAL, True),
    (Stage.TEST, False),
)
_CELL_DECIMALS = 4
_DEFAULT_HEADER_STYLE = "bold #61afef"
_IMPROVED_STYLE = "#7ee787"
_WORSE_STYLE = "#e06c75"
_MISSING = Text("—", style="dim")


def _parse_stage_key(logged: str) -> tuple[Stage, str] | None:
    stage_name, separator, series = logged.partition("/")
    if not separator or not series or stage_name not in Stage:
        return None
    return Stage(stage_name), series


def _is_loss_series(series: str) -> bool:
    return (
        series == "loss"
        or series.startswith("loss_")
        or series.endswith("/loss")
        or "/loss/" in series
        or "/loss_" in series
    )


class MetricHistory:
    """Track latest values, pass-to-pass deltas, and best scores per stage and metric series."""

    def __init__(self, directions: Mapping[str, bool | None] | None = None) -> None:
        self._directions: dict[str, bool | None] = dict(directions or {})
        self.current: dict[tuple[Stage, str], float] = {}
        self.moves: dict[tuple[Stage, str], float] = {}
        self.best: dict[tuple[Stage, str], float] = {}
        self.best_moves: dict[tuple[Stage, str], float] = {}

    def declare(self, directions: Mapping[str, bool | None]) -> None:
        """Merge declared ``series -> higher_is_better`` directions without clearing history."""
        self._directions.update(directions)

    def higher_is_better(self, series: str) -> bool | None:
        """Return whether larger is better, ``False`` for losses, or ``None`` when unranked."""
        if series in self._directions:
            return self._directions[series]
        return False if _is_loss_series(series) else None

    def observe(self, stage: Stage, series: str, value: float) -> None:
        """Record one completed-pass scalar reading, updating its delta and best score."""
        key = (stage, series)
        previous = self.current.get(key)
        if previous is not None and math.isfinite(value) and math.isfinite(previous):
            delta = value - previous
            if delta == 0.0:
                self.moves.pop(key, None)
            else:
                self.moves[key] = delta
        else:
            self.moves.pop(key, None)

        self.current[key] = value
        if not math.isfinite(value):
            self.best_moves.pop(key, None)
            return
        higher_is_better = self.higher_is_better(series)
        if higher_is_better is None:
            return
        best = self.best.get(key)
        if best is None:
            self.best[key] = value
        elif (value > best) if higher_is_better else (value < best):
            self.best_moves[key] = value - best
            self.best[key] = value
        else:
            self.best_moves.pop(key, None)


def _format_cell(value: float, delta: float | None, higher_is_better: bool | None) -> Text:
    cell = Text(f"{value:.{_CELL_DECIMALS}f}")
    if delta is None or delta == 0.0 or higher_is_better is None:
        return cell
    improved = delta > 0 if higher_is_better else delta < 0
    arrow = "▲" if delta > 0 else "▼"
    cell.append(f" {arrow}{abs(delta):.{_CELL_DECIMALS}f}", style=_IMPROVED_STYLE if improved else _WORSE_STYLE)
    return cell


def render_metrics_table(history: MetricHistory, *, header_style: str = _DEFAULT_HEADER_STYLE) -> Table | None:
    """Build a Rich table of observed metrics across active stages, or ``None`` before any readings arrive."""
    if not history.current:
        return None

    active_columns = [
        (stage, is_best)
        for stage, is_best in _COLUMNS
        if any(key_stage is stage for key_stage, _ in (history.best if is_best else history.current))
    ]
    if not active_columns:
        return None

    table = Table(show_header=True, header_style=header_style, border_style="dim")
    table.add_column("Metric")
    for stage, is_best in active_columns:
        title = f"Best ({stage})" if is_best else stage.capitalize()
        table.add_column(title, justify="right")

    rows: dict[str, dict[tuple[Stage, bool], Text]] = {}
    for (stage, series), value in history.current.items():
        rows.setdefault(series, {})[stage, False] = _format_cell(
            value,
            history.moves.get((stage, series)),
            history.higher_is_better(series),
        )
    for (stage, series), value in history.best.items():
        rows.setdefault(series, {})[stage, True] = _format_cell(
            value,
            history.best_moves.get((stage, series)),
            history.higher_is_better(series),
        )

    for series in sorted(rows, key=lambda name: (name != "loss", name)):
        table.add_row(Text(series), *(rows[series].get(col, _MISSING) for col in active_columns))
    return table


@callback_registry.register("progress")
class MetricsProgressBar(RichProgressBar):
    """Lightning ``RichProgressBar`` that prints a per-stage metrics table once per completed epoch.

    The progress bar itself stays single-line during training; the table is emitted once per
    completed epoch and after test or standalone validation so non-interactive logs (such as
    ClearML Console) stay compact.

    Args:
        metric_filters (str | Sequence[str] | None): Optional substring filter(s); only metrics whose
            series name contains at least one token are shown. ``None`` shows all headline metrics.
        show_per_class (bool): Include expanded per-class scalar keys (e.g. ``label/per_class_f1_0``).
            Defaults to ``False``.
        header_style (str): Rich style for table headers. Defaults to ``"bold #61afef"``.
        **options (Any): Extra keyword arguments forwarded to ``RichProgressBar``.
    """

    def __init__(
        self,
        metric_filters: str | Sequence[str] | None = None,
        *,
        show_per_class: bool = False,
        header_style: str = _DEFAULT_HEADER_STYLE,
        **options: Any,
    ) -> None:
        if not isinstance(show_per_class, bool):
            raise ConfigError(f"MetricsProgressBar.show_per_class must be a bool, got {show_per_class!r}.")
        self._filters = (
            None
            if metric_filters is None
            else normalize_input_names(metric_filters, field="MetricsProgressBar.metric_filters")
        )
        self._show_per_class = show_per_class
        self._header_style = header_style
        self._history = MetricHistory()
        super().__init__(**options)

    @property
    def history(self) -> MetricHistory:
        """Accumulated per-stage metric history."""
        return self._history

    @override
    def setup(self, trainer: lightning.Trainer, pl_module: lightning.LightningModule, stage: str) -> None:
        super().setup(trainer, pl_module, stage)
        get_directions = getattr(pl_module, "metric_directions", None)
        if callable(get_directions):
            self._history.declare(get_directions())

    @override
    def get_metrics(self, trainer: lightning.Trainer, pl_module: lightning.LightningModule) -> dict[str, Any]:
        """Keep the bar line clean because all measurements render in the table below it."""
        del trainer, pl_module
        return {}

    def _print_table(self) -> None:
        if self.is_disabled:
            return
        table = render_metrics_table(self._history, header_style=self._header_style)
        if table is None:
            return
        if any(getattr(handler, "supports_renderable", False) for handler in logging.getLogger().handlers):
            log.info("", extra={"renderable": table})
            return
        console = self.progress.console if self.progress is not None else self._console
        if console is not None:
            console.print(table)

    @override
    def on_train_epoch_start(self, trainer: lightning.Trainer, pl_module: lightning.LightningModule) -> None:
        # TrainingModule publishes train epoch metrics after ordinary callbacks' on_train_epoch_end.
        if trainer.current_epoch > 0:
            self._observe_stage(trainer, pl_module, Stage.TRAIN)
            self._print_table()
        super().on_train_epoch_start(trainer, pl_module)

    @override
    def on_validation_start(self, trainer: lightning.Trainer, pl_module: lightning.LightningModule) -> None:
        super().on_validation_start(trainer, pl_module)
        if self.is_enabled and self.progress is not None and self.train_progress_bar_id is not None:
            # Keep the live display single-line during validation so non-interactive logs do not repeat the train bar.
            self.progress.update(self.train_progress_bar_id, visible=False)

    @override
    def on_validation_end(self, trainer: lightning.Trainer, pl_module: lightning.LightningModule) -> None:
        if not trainer.sanity_checking:
            self._observe_stage(trainer, pl_module, Stage.VAL)
        super().on_validation_end(trainer, pl_module)
        if not trainer.sanity_checking and trainer.state.fn != TrainerFn.FITTING:
            self._print_table()

    @override
    def on_train_end(self, trainer: lightning.Trainer, pl_module: lightning.LightningModule) -> None:
        self._observe_stage(trainer, pl_module, Stage.TRAIN)
        super().on_train_end(trainer, pl_module)
        self._print_table()

    @override
    def on_test_end(self, trainer: lightning.Trainer, pl_module: lightning.LightningModule) -> None:
        self._observe_stage(trainer, pl_module, Stage.TEST)
        super().on_test_end(trainer, pl_module)
        self._print_table()

    def _observe_stage(
        self,
        trainer: lightning.Trainer,
        pl_module: lightning.LightningModule,
        target_stage: Stage,
    ) -> None:
        get_hidden_keys = getattr(pl_module, "hidden_metric_keys", None)
        if callable(get_hidden_keys):
            hidden_keys: set[str] = get_hidden_keys(show_per_class=self._show_per_class)
        else:
            get_class_keys = getattr(pl_module, "class_metric_keys", None)
            hidden_keys = get_class_keys() if (not self._show_per_class and callable(get_class_keys)) else set()

        for logged, value in trainer.callback_metrics.items():
            if logged in hidden_keys:
                continue
            parsed = _parse_stage_key(logged)
            if parsed is None:
                continue
            stage, series = parsed
            if stage is not target_stage:
                continue
            if self._filters is not None and not any(token in series for token in self._filters):
                continue
            self._history.observe(stage, series, float(value))
