"""Unit tests for centralized process logging and RunConfig log_level validation."""

import logging
from pathlib import Path

import pytest
from pydantic import ValidationError

from mlfw.config import LogLevel, RunConfig
from mlfw.core import ConfigError
from mlfw.pipeline import configure_logging, reset_logging


def test_configure_logging_writes_to_file_without_duplicating_on_reconfigure(tmp_path: Path) -> None:
    try:
        log_file = tmp_path / "logs" / "run.log"
        configure_logging("INFO", log_file=log_file)
        configure_logging("DEBUG", log_file=log_file)

        logger = logging.getLogger("mlfw.test_logger")
        logger.debug("hello debug")

        for handler in logging.getLogger().handlers:
            handler.flush()

        lines = [line for line in log_file.read_text(encoding="utf-8").splitlines() if "hello debug" in line]
        assert len(lines) == 1
        assert logging.getLogger("PIL").level == logging.WARNING
    finally:
        reset_logging()


def test_configure_logging_rejects_unknown_level() -> None:
    with pytest.raises(ConfigError, match="Unsupported logging level"):
        configure_logging("VERBOSE")


def test_run_config_log_level_enum_and_validation() -> None:
    cfg = RunConfig(log_level=LogLevel.DEBUG)
    assert cfg.log_level == "DEBUG"

    with pytest.raises(ValidationError):
        RunConfig.model_validate({"log_level": "INVALID"})
