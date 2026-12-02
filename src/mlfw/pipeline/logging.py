"""Centralized stdlib + Rich logging configuration for CLI and Python runs."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

from rich.logging import RichHandler

from mlfw.core import ConfigError

_DEFAULT_NOISY_LOGGERS: tuple[str, ...] = ("PIL", "urllib3", "matplotlib")
_OWNED_HANDLERS: list[logging.Handler] = []


def reset_logging() -> None:
    """Close and detach all logging handlers previously installed by `configure_logging`."""
    root = logging.getLogger()
    for handler in _OWNED_HANDLERS:
        if handler in root.handlers:
            root.removeHandler(handler)
        handler.close()
    _OWNED_HANDLERS.clear()


def configure_logging(
    level: str = "INFO",
    log_file: Path | None = None,
    *,
    noisy_loggers: Sequence[str] = _DEFAULT_NOISY_LOGGERS,
) -> logging.Logger:
    """Configure root logging with Rich console output and optional plain-text run.log."""
    resolved_level = logging.getLevelNamesMapping().get(level.upper())
    if resolved_level is None:
        raise ConfigError(f"Unsupported logging level: '{level}'")

    reset_logging()
    root = logging.getLogger()
    root.setLevel(resolved_level)

    console_handler = RichHandler(rich_tracebacks=True, show_path=False)
    console_handler.setLevel(resolved_level)
    console_handler.setFormatter(logging.Formatter("%(name)s: %(message)s"))
    root.addHandler(console_handler)
    _OWNED_HANDLERS.append(console_handler)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        file_handler.setLevel(resolved_level)
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"),
        )
        root.addHandler(file_handler)
        _OWNED_HANDLERS.append(file_handler)

    for noisy_name in noisy_loggers:
        logging.getLogger(noisy_name).setLevel(logging.WARNING)

    return root
