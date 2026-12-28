"""Lightning delivery for an experiment tracker."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from lightning import LightningModule
from lightning.pytorch.loggers import Logger
from lightning.pytorch.utilities.rank_zero import rank_zero_only

from mlfw.core import (
    ArtifactKind,
    ArtifactTracker,
    ConfigError,
    Curve,
    ExperimentTracker,
    FrameworkError,
    HtmlTracker,
    Matrix,
    Stage,
    SummaryTracker,
)
from mlfw.metrics.results import MetricResults

log = logging.getLogger(__name__)


class TrackerLogger(Logger):
    """Send Lightning's reduced scalars without interrupting checkpoint selection on delivery errors."""

    # Lightning appends these to save_dir when choosing the default checkpoint directory.
    name = ""
    version = ""

    def __init__(self, destination: str, tracker: ExperimentTracker, module: LightningModule, run_dir: Path) -> None:
        super().__init__()
        self.destination = destination
        self.tracker = tracker
        self.module = module
        self._save_dir = str(run_dir)
        self._class_series: dict[str, Mapping[str, tuple[str, str]]] = {}
        self.error: FrameworkError | None = None

    @property
    def save_dir(self) -> str:
        return self._save_dir

    def log_hyperparams(self, params: Any, *args: Any, **kwargs: Any) -> None:
        """The pipeline sends the complete config once, before fit."""

    def set_class_series(self, stage: Stage, series: Mapping[str, tuple[str, str]]) -> None:
        """Record class-name mappings for the stage's expanded scalar keys."""
        self._class_series[stage] = series

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        """Align stage measurements with the model step and honor callback steps."""
        for key, value in metrics.items():
            if key == "epoch":
                continue
            stage, separator, _ = key.partition("/")
            iteration = self.module.global_step if step is None or (separator and stage in Stage) else step
            series = self._class_series.get(stage, {}).get(key)
            self._write(self.tracker.log_scalar, key, float(value), step=iteration, class_series=series)

    def log_curve(self, title: str, series: str, curve: Curve, *, step: int) -> None:
        """Deliver one prepared curve at the given model step."""
        self._write(self.tracker.log_curve, title, series, curve, step=step)

    def log_matrix(self, title: str, matrix: Matrix, *, step: int) -> None:
        """Deliver one prepared matrix at the given model step."""
        self._write(self.tracker.log_matrix, title, matrix, step=step)

    def log_html(self, title: str, series: str, html: str, *, step: int) -> None:
        """Deliver one self-contained HTML page without interrupting training or silencing metrics."""
        rank = int(getattr(rank_zero_only, "rank", 0) or 0)
        if not isinstance(self.tracker, HtmlTracker) or rank != 0 or self.module.global_rank != 0:
            return
        try:
            self.tracker.log_html(title, series, html, step=step)
        except Exception as exc:
            log.warning("tracking.%s failed to upload HTML '%s/%s': %s", self.destination, title, series, exc)

    def log_summary(self, metrics: Mapping[str, float]) -> None:
        """Deliver run-level summary metrics without interrupting completion or silencing artifacts."""
        rank = int(getattr(rank_zero_only, "rank", 0) or 0)
        if not metrics or not isinstance(self.tracker, SummaryTracker) or rank != 0 or self.module.global_rank != 0:
            return
        try:
            self.tracker.log_summary(metrics)
        except Exception as exc:
            log.warning("tracking.%s failed to report summary metrics: %s", self.destination, exc)

    def log_artifact(
        self,
        path: Path,
        *,
        sidecars: Sequence[Path] = (),
        kind: ArtifactKind | str = ArtifactKind.ARTIFACT,
    ) -> bool:
        """Deliver one run file without interrupting training or silencing subsequent metrics."""
        rank = int(getattr(rank_zero_only, "rank", 0) or 0)
        if not isinstance(self.tracker, ArtifactTracker) or rank != 0 or self.module.global_rank != 0:
            return True
        try:
            self.tracker.log_artifact(path, sidecars=sidecars, kind=kind)
        except Exception as exc:
            log.warning("tracking.%s failed to upload %s '%s': %s", self.destination, kind, path.name, exc)
            return False
        return True

    @rank_zero_only
    def _write(self, send: Callable[..., None], key: str, *args: Any, **kwargs: Any) -> None:
        if self.error is not None:
            return
        try:
            send(key, *args, **kwargs)
        except Exception as exc:
            self.error = FrameworkError(f"tracking.{self.destination} failed to report '{key}': {exc}")
            log.exception("%s", self.error)


def publish_epoch(module: LightningModule, stage: Stage, results: MetricResults) -> None:
    """Let Lightning deliver scalars, and share each prepared chart across destinations."""
    loggers = [logger for logger in module.loggers if isinstance(logger, TrackerLogger)]
    if results.first_chart is not None and not loggers:
        raise ConfigError(f"{results.first_chart} requires tracking. Configure a tracker.")

    for logger in loggers:
        # Lightning delivers reduced scalars after the epoch hook, sometimes after another stage.
        logger.set_class_series(stage, results.scalar_series)
    for key, value in results.scalars.items():
        module.log(key, value, prog_bar=False)
    if module.global_rank != 0:
        return
    for title, series, curve in results.prepared_curves():
        for logger in loggers:
            logger.log_curve(title, series, curve, step=module.global_step)
    for title, matrix in results.prepared_matrices():
        for logger in loggers:
            logger.log_matrix(title, matrix, step=module.global_step)
