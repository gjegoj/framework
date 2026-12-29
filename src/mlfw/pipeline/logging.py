"""Centralized rank-zero-aware stdlib + Rich logging and shared terminal palette."""

from __future__ import annotations

import io
import logging
import math
import re
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, ClassVar

import lightning
from lightning.pytorch.utilities.rank_zero import rank_zero_only
from rich import get_console
from rich.console import Console, RenderableType
from rich.highlighter import NullHighlighter
from rich.logging import RichHandler
from rich.markup import escape
from rich.panel import Panel
from rich.style import Style
from rich.syntax import ANSISyntaxTheme, Syntax
from rich.table import Table
from rich.text import Text
from rich.traceback import Traceback

from mlfw.core import ConfigError, EvaluationResult, FrameworkError
from mlfw.export import ExportManifest


class Palette(StrEnum):
    """Single terminal color palette shared across logs, YAML panels, and CLI output."""

    MUTED = "dim"
    ACCENT = "#61afef"
    SUCCESS = "#7ee787"
    WARNING = "#e5c07b"
    ERROR = "#e06c75"


YAML_THEME = ANSISyntaxTheme(
    {
        ("Name", "Tag"): Style(color=Palette.SUCCESS),
        ("Name", "Variable"): Style(color=Palette.ACCENT),
        ("Literal",): Style(color=Palette.ACCENT),
        ("Punctuation",): Style(dim=True),
        ("Comment",): Style(dim=True),
    },
)

_LOG_FORMAT = "[%(asctime)s][%(levelname)s][%(name)s] - %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
_RENDER_WIDTH = 120
_LOGGED_ATTR = "_mlfw_logged"
_DEFAULT_NOISY_LOGGERS: tuple[str, ...] = ("PIL", "urllib3", "matplotlib")
_CAPTURED_LOGGERS: tuple[str, ...] = ("lightning", "lightning.fabric", "lightning.pytorch")
_LEVEL_STYLES: dict[int, str] = {
    logging.DEBUG: Palette.MUTED,
    logging.INFO: Palette.SUCCESS,
    logging.WARNING: Palette.WARNING,
    logging.ERROR: f"bold {Palette.ERROR}",
    logging.CRITICAL: f"bold white on {Palette.ERROR}",
}
_TOKEN_HIGHLIGHT_RE = re.compile(
    r"(?P<path>(?<![:/\w])(?:/[\w.\-]+){2,})"
    r"|(?P<quoted>'[^'\n]+')"
    r"|(?P<source>\b[\w\-]+\.py:\d+\b)"
    r"|(?P<number>(?<![\w/.])\d+(?:\.\d+)?(?![\w/]))",
)


@dataclass(slots=True)
class _LoggingState:
    handlers: list[logging.Handler] = field(default_factory=list)
    saved_loggers: dict[str, tuple[list[logging.Handler], bool]] = field(default_factory=dict)
    saved_root_level: int | None = None
    saved_levels: dict[str, int] = field(default_factory=dict)
    saved_formatwarning: Any = None
    captured_warnings: bool = False


_STATE = _LoggingState()


def global_rank() -> int:
    """Return the current process global rank tracked by Lightning."""
    return int(getattr(rank_zero_only, "rank", 0) or 0)


def _filter_by_rank(record: logging.LogRecord) -> bool:
    rank = global_rank()
    if rank == 0:
        return True
    if record.levelno >= logging.ERROR:
        prefix = f"[rank {rank}] "
        if not str(record.msg).startswith(prefix):
            record.msg = f"{prefix}{record.msg}"
        return True
    return False


def _style_token(match: re.Match[str]) -> str:
    token = match.group(0)
    style = "underline" if match.group("path") is not None else Palette.ACCENT
    return f"[{style}]{token}[/{style}]"


class _ConsoleFormatter(logging.Formatter):
    """Matches ``run.log`` structure while highlighting header and value tokens with ``Palette``."""

    def format(self, record: logging.LogRecord) -> str:
        timestamp = self.formatTime(record, self.datefmt)
        level_style = _LEVEL_STYLES.get(record.levelno, "bold")
        message = _TOKEN_HIGHLIGHT_RE.sub(_style_token, escape(record.getMessage()))
        return (
            f"[{Palette.MUTED}]{escape(f'[{timestamp}]')}[/{Palette.MUTED}]"
            f"[{level_style}]{escape(f'[{record.levelname}]')}[/{level_style}]"
            f"[{Palette.ACCENT}]{escape(f'[{record.name}]')}[/{Palette.ACCENT}] - {message}"
        )


def render_config_panel(yaml_text: str) -> Panel:
    """Build the styled YAML configuration panel for console and ``run.log`` output."""
    return Panel(
        Syntax(
            yaml_text,
            "yaml",
            theme=YAML_THEME,
            background_color=None,
            word_wrap=True,
        ),
        title="Run",
        border_style=Palette.MUTED,
        width=_RENDER_WIDTH,
    )


def render_export_table(manifest: ExportManifest) -> Table:
    """Build a compact Rich summary table of exported artifacts and verification parity."""
    table = Table(title="Exported", border_style=Palette.MUTED)
    table.add_column("Target", style=Palette.ACCENT)
    table.add_column("File", style=Palette.SUCCESS)
    table.add_column("Sidecars")
    table.add_column("Batches", justify="right")
    table.add_column("Max diff", justify="right")
    table.add_column("Tol. used", justify="right")

    for record in manifest.artifacts:
        sidecars = ", ".join(record.sidecars) or "-"
        if record.parity is None:
            batches, max_diff, tolerance = "unverified", "-", "-"
        else:
            batches = ", ".join(str(size) for size in record.parity.batches)
            max_diff = f"{record.parity.max_diff:.2e}"
            tolerance = f"{record.parity.allowance_used:.1%}"
        table.add_row(record.name, record.file, sidecars, batches, max_diff, tolerance)
    return table


def render_test_by_source_table(result: EvaluationResult) -> Table | None:
    """Build a compact Rich table comparing overall and per-source test scalar metrics."""
    if not result.by_source:
        return None
    sources = tuple(result.by_source)
    metric_keys = sorted({key for source_metrics in result.by_source.values() for key in source_metrics})
    if not metric_keys:
        return None

    table = Table(
        title="Test by source",
        show_header=True,
        header_style=f"bold {Palette.ACCENT}",
        border_style=Palette.MUTED,
    )
    table.add_column("Metric")
    table.add_column("Overall", justify="right")
    for src in sources:
        table.add_column(Text(src), justify="right")

    def _cell(value: float | None) -> Text:
        if value is None or not math.isfinite(value):
            return Text("—", style=Palette.MUTED)
        return Text(f"{value:.4f}")

    for key in metric_keys:
        table.add_row(
            Text(key.removeprefix("test/")),
            _cell(result.metrics.get(key)),
            *(_cell(result.by_source[src].get(key)) for src in sources),
        )
    return table


class _ConsoleHandler(RichHandler):
    """Follows ``rich.get_console()`` dynamically so logs never collide with Lightning's ``RichProgressBar``."""

    supports_renderable: ClassVar[bool] = True

    def __init__(self) -> None:
        super().__init__(
            rich_tracebacks=True,
            tracebacks_code_width=None,
            show_time=False,
            show_path=False,
            show_level=False,
            markup=True,
            highlighter=NullHighlighter(),
        )

    def emit(self, record: logging.LogRecord) -> None:
        renderable = getattr(record, "renderable", None)
        if renderable is not None:
            console = get_console()
            if isinstance(renderable, Traceback):
                # Start on a fresh line so an un-terminated cursor-restore escape from RichProgressBar doesn't shift it.
                console.line()
            console.print(renderable)
            return
        self.console = get_console()
        super().emit(record)


class _FileFormatter(logging.Formatter):
    """Format standard log records and render attached Rich objects as plain UTF-8 text."""

    def format(self, record: logging.LogRecord) -> str:
        renderable = getattr(record, "renderable", None)
        if renderable is None:
            return super().format(record)
        timestamp = self.formatTime(record, self.datefmt)
        prefix = f"[{timestamp}][{record.levelname}][{record.name}]"
        header = record.getMessage()
        buffer = io.StringIO()
        Console(file=buffer, no_color=True, width=_RENDER_WIDTH, force_terminal=False).print(renderable)
        rendered = buffer.getvalue().rstrip("\n")
        return f"{prefix} - {header}\n{rendered}" if header else f"{prefix}\n{rendered}"


def _compact_formatwarning(
    message: Warning | str,
    category: type[Warning],
    filename: str,
    lineno: int,
    line: str | None = None,
) -> str:
    del line
    return f"{Path(filename).name}:{lineno} ({category.__name__}): {message}"


def _attach_handler(
    root: logging.Logger,
    handler: logging.Handler,
    level: int,
    formatter: logging.Formatter,
) -> None:
    handler.setLevel(level)
    handler.setFormatter(formatter)
    handler.addFilter(_filter_by_rank)
    root.addHandler(handler)
    _STATE.handlers.append(handler)


def log_renderable(
    logger: logging.Logger,
    renderable: RenderableType,
    message: str = "",
    *,
    level: int = logging.INFO,
) -> None:
    """Emit a Rich renderable through the unified console and ``run.log`` logging handlers."""
    logger.log(level, message, extra={"renderable": renderable})


def is_exception_logged(exc: BaseException) -> bool:
    """Return whether ``exc`` has already been emitted through ``log_exception``."""
    return bool(getattr(exc, _LOGGED_ATTR, False))


def log_exception(logger: logging.Logger, exc: BaseException) -> None:
    """Log a terminal exception once through unified console and ``run.log`` handlers."""
    if is_exception_logged(exc):
        return
    if isinstance(exc, KeyboardInterrupt):
        logger.warning("Run interrupted by user.")
    elif isinstance(exc, FrameworkError):
        logger.error("%s: %s", exc.label, exc)
    else:
        traceback = Traceback.from_exception(
            type(exc),
            exc,
            exc.__traceback__,
            width=_RENDER_WIDTH,
            code_width=None,
            show_locals=False,
            max_frames=20,
            suppress=[lightning],
        )
        log_renderable(logger, traceback, f"{type(exc).__name__}: {exc}", level=logging.ERROR)
    setattr(exc, _LOGGED_ATTR, True)


def reset_logging() -> None:
    """Close owned handlers and restore third-party loggers and Python warning hooks."""
    root = logging.getLogger()
    for handler in _STATE.handlers:
        if handler in root.handlers:
            root.removeHandler(handler)
        handler.close()
    _STATE.handlers.clear()

    for name, (handlers, propagate) in _STATE.saved_loggers.items():
        logger = logging.getLogger(name)
        logger.handlers[:] = handlers
        logger.propagate = propagate
    _STATE.saved_loggers.clear()

    if _STATE.saved_root_level is not None:
        root.setLevel(_STATE.saved_root_level)
        _STATE.saved_root_level = None
    for name, level in _STATE.saved_levels.items():
        logging.getLogger(name).setLevel(level)
    _STATE.saved_levels.clear()

    if _STATE.captured_warnings:
        logging.captureWarnings(False)
        _STATE.captured_warnings = False
    if _STATE.saved_formatwarning is not None:
        warnings.formatwarning = _STATE.saved_formatwarning
        _STATE.saved_formatwarning = None


def configure_logging(
    level: str = "INFO",
    log_file: Path | None = None,
    *,
    noisy_loggers: Sequence[str] = _DEFAULT_NOISY_LOGGERS,
) -> logging.Logger:
    """Configure unified root logging with Rich console output, warnings capture, and rank-0 run.log."""
    resolved_level = logging.getLevelNamesMapping().get(level.upper())
    if resolved_level is None:
        raise ConfigError(f"Unsupported logging level: '{level}'")

    warnings.filterwarnings("ignore", message=r".*LeafSpec.*is deprecated", category=FutureWarning)
    reset_logging()

    root = logging.getLogger()
    _STATE.saved_root_level = root.level
    root.setLevel(resolved_level)
    _attach_handler(root, _ConsoleHandler(), resolved_level, _ConsoleFormatter(datefmt=_DATE_FORMAT))

    if log_file is not None and global_rank() == 0:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        _attach_handler(root, file_handler, resolved_level, _FileFormatter(_LOG_FORMAT, datefmt=_DATE_FORMAT))

    for name in _CAPTURED_LOGGERS:
        logger = logging.getLogger(name)
        _STATE.saved_loggers[name] = (list(logger.handlers), logger.propagate)
        logger.handlers.clear()
        logger.propagate = True

    _STATE.saved_formatwarning = warnings.formatwarning
    warnings.formatwarning = _compact_formatwarning
    before_showwarning = warnings.showwarning
    logging.captureWarnings(True)
    _STATE.captured_warnings = warnings.showwarning is not before_showwarning

    for noisy_name in noisy_loggers:
        noisy_logger = logging.getLogger(noisy_name)
        _STATE.saved_levels[noisy_name] = noisy_logger.level
        noisy_logger.setLevel(logging.WARNING)

    return root
