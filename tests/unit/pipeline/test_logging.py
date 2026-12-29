"""Unit tests for centralized process logging and RunConfig log_level validation."""

import io
import logging
import warnings
from pathlib import Path

import pytest
from pydantic import ValidationError
from rich.console import Console
from rich.table import Table

from mlfw.config import RunConfig
from mlfw.core import ConfigError, EvaluationResult
from mlfw.pipeline import configure_logging, is_exception_logged, log_exception, log_renderable, reset_logging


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
        assert "[DEBUG][mlfw.test_logger] - hello debug" in lines[0]
        assert "," not in lines[0].split("]", maxsplit=1)[0]
        assert logging.getLogger("PIL").level == logging.WARNING
    finally:
        reset_logging()


def test_configure_logging_routes_lightning_loggers_into_run_log_and_restores_them(tmp_path: Path) -> None:
    lightning_logger = logging.getLogger("lightning.pytorch")
    before_handlers = list(lightning_logger.handlers)
    before_propagate = lightning_logger.propagate
    log_file = tmp_path / "run.log"

    try:
        configure_logging("INFO", log_file=log_file)
        assert lightning_logger.propagate is True
        assert lightning_logger.handlers == []

        lightning_logger.info("lightning unified line")
        for handler in logging.getLogger().handlers:
            handler.flush()

        text = log_file.read_text(encoding="utf-8")
        assert "[INFO][lightning.pytorch] - lightning unified line" in text
    finally:
        reset_logging()

    assert list(lightning_logger.handlers) == before_handlers
    assert lightning_logger.propagate is before_propagate


def test_configure_logging_captures_python_warnings_in_compact_format_and_restores(tmp_path: Path) -> None:
    original_format = warnings.formatwarning
    log_file = tmp_path / "run.log"

    try:
        configure_logging("INFO", log_file=log_file)
        warnings.warn("low worker count", UserWarning, stacklevel=1)
        for handler in logging.getLogger().handlers:
            handler.flush()

        text = log_file.read_text(encoding="utf-8")
        assert "[WARNING][py.warnings] - test_logging.py:" in text
        assert "(UserWarning): low worker count" in text
    finally:
        reset_logging()

    assert warnings.formatwarning is original_format


def test_console_formatter_preserves_logger_name_and_literal_brackets(monkeypatch: pytest.MonkeyPatch) -> None:
    buffer = io.StringIO()
    console = Console(file=buffer, width=200, no_color=True)
    monkeypatch.setattr("mlfw.pipeline.logging.get_console", lambda: console)
    try:
        configure_logging("INFO")
        logging.getLogger("mlfw.test").info("literal [red]tag[/red] and 'species' (42) at /tmp/a.ckpt")
    finally:
        reset_logging()

    rendered = buffer.getvalue()
    assert "[INFO][mlfw.test] - literal [red]tag[/red] and 'species' (42) at /tmp/a.ckpt" in rendered


def test_configure_logging_suppresses_non_error_logs_and_file_handler_on_non_zero_rank(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from lightning.pytorch.utilities.rank_zero import rank_zero_only

    monkeypatch.setattr(rank_zero_only, "rank", 1)
    log_file = tmp_path / "worker" / "run.log"
    records: list[logging.LogRecord] = []

    try:
        root = configure_logging("INFO", log_file=log_file)
        assert not log_file.exists()

        console_handler = root.handlers[-1]
        original_emit = console_handler.emit
        monkeypatch.setattr(console_handler, "emit", records.append)

        logger = logging.getLogger("mlfw.worker_test")
        logger.info("worker info should be suppressed")
        logger.warning("worker warning should be suppressed")
        logger.error("worker failure %s", "oom")

        monkeypatch.setattr(console_handler, "emit", original_emit)
    finally:
        reset_logging()

    assert len(records) == 1
    assert records[0].levelno == logging.ERROR
    assert records[0].getMessage() == "[rank 1] worker failure oom"


def test_configure_logging_rejects_unknown_level() -> None:
    with pytest.raises(ConfigError, match="Unsupported logging level"):
        configure_logging("VERBOSE")


def test_run_config_log_level_validation() -> None:
    cfg = RunConfig(name="test", log_level="DEBUG")
    assert cfg.log_level == "DEBUG"

    with pytest.raises(ValidationError):
        RunConfig.model_validate({"log_level": "INVALID"})


def test_log_renderable_writes_rich_to_console_and_plain_text_to_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    buffer = io.StringIO()
    console = Console(file=buffer, width=160, no_color=True)
    monkeypatch.setattr("mlfw.pipeline.logging.get_console", lambda: console)
    log_file = tmp_path / "run.log"
    table = Table(title="Demo")
    table.add_column("Metric")
    table.add_column("Value")
    table.add_row("loss", "0.5000")

    try:
        configure_logging("INFO", log_file=log_file)
        log_renderable(logging.getLogger("mlfw.demo"), table, "Summary:")
        for handler in logging.getLogger().handlers:
            handler.flush()
    finally:
        reset_logging()

    console_out = buffer.getvalue()
    file_out = log_file.read_text(encoding="utf-8")
    assert "Demo" in console_out and "0.5000" in console_out
    assert "[INFO][mlfw.demo] - Summary:" in file_out
    assert "Demo" in file_out and "0.5000" in file_out
    assert "\x1b[" not in file_out


def test_log_renderable_is_suppressed_on_non_zero_rank(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from lightning.pytorch.utilities.rank_zero import rank_zero_only

    buffer = io.StringIO()
    console = Console(file=buffer, width=160, no_color=True)
    monkeypatch.setattr("mlfw.pipeline.logging.get_console", lambda: console)
    monkeypatch.setattr(rank_zero_only, "rank", 1)
    table = Table(title="Hidden")

    try:
        configure_logging("INFO", log_file=tmp_path / "run.log")
        log_renderable(logging.getLogger("mlfw.demo"), table, "Summary:")
    finally:
        reset_logging()

    assert buffer.getvalue() == ""
    assert not (tmp_path / "run.log").exists()


def test_log_exception_formats_runtime_framework_and_interrupt_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    buffer = io.StringIO()
    console = Console(file=buffer, width=160, no_color=True)
    monkeypatch.setattr("mlfw.pipeline.logging.get_console", lambda: console)
    log_file = tmp_path / "run.log"
    logger = logging.getLogger("mlfw.err")

    try:
        configure_logging("INFO", log_file=log_file)

        def _boom() -> None:
            raise RuntimeError("worker crashed")

        try:
            _boom()
        except RuntimeError as runtime_exc:
            log_exception(logger, runtime_exc)
            log_exception(logger, runtime_exc)
            assert is_exception_logged(runtime_exc) is True

        framework_exc = ConfigError("bad lr")
        log_exception(logger, framework_exc)
        log_exception(logger, framework_exc)
        assert is_exception_logged(framework_exc) is True

        interrupt_exc = KeyboardInterrupt()
        log_exception(logger, interrupt_exc)
        log_exception(logger, interrupt_exc)
        assert is_exception_logged(interrupt_exc) is True

        for handler in logging.getLogger().handlers:
            handler.flush()
    finally:
        reset_logging()

    file_out = log_file.read_text(encoding="utf-8")
    console_out = buffer.getvalue()
    assert file_out.count("[ERROR][mlfw.err] - RuntimeError: worker crashed") == 1
    assert "Traceback (most recent call last)" in file_out
    tb_header = next(line for line in file_out.splitlines() if "Traceback (most recent call last)" in line)
    assert len(tb_header) == 120
    assert console_out.startswith("\n")
    console_tb_header = next(line for line in console_out.splitlines() if "Traceback (most recent call last)" in line)
    assert len(console_tb_header) == 120
    assert "Traceback (most recent call last)" in console_out
    assert "\x1b[" not in file_out
    assert file_out.count("[ERROR][mlfw.err] - Config error: bad lr") == 1
    assert file_out.count("[WARNING][mlfw.err] - Run interrupted by user.") == 1


def test_render_config_panel_omits_default_background_ansi_code() -> None:
    from mlfw.pipeline.logging import render_config_panel

    buffer = io.StringIO()
    Console(file=buffer, force_terminal=True, color_system="truecolor", width=160).print(
        render_config_panel("project: pet\nmax_epochs: 3\n")
    )
    rendered = buffer.getvalue()
    assert "project" in rendered
    assert "49m" not in rendered

    plain = io.StringIO()
    Console(file=plain, no_color=True, width=160).print(render_config_panel("project: pet\nmax_epochs: 3\n"))
    assert len(plain.getvalue().splitlines()[0]) == 120


def test_render_test_by_source_table_uses_exact_source_entries_and_escapes_brackets() -> None:
    from mlfw.pipeline.logging import render_test_by_source_table

    assert render_test_by_source_table(EvaluationResult(metrics={"test/cls/acc": 0.9})) is None
    assert (
        render_test_by_source_table(EvaluationResult(metrics={"test/cls/acc": 0.9}, by_source={"a": {}, "b": {}}))
        is None
    )

    table = render_test_by_source_table(
        EvaluationResult(
            metrics={
                "test/age/mae": 10.0,
                "test/cls/acc": 0.9,
            },
            by_source={
                "web": {"test/age/mae": 0.0, "test/cls/acc": 0.95},
                "web/eu": {"test/age/mae": 30.0},
                "web[test]": {"test/age/mae": 12.5},
            },
        )
    )
    assert table is not None
    console = Console(width=140, no_color=True, force_terminal=False)
    with console.capture() as capture:
        console.print(table)
    rendered = capture.get()
    assert "Test by source" in rendered
    assert "web/eu" in rendered
    assert "web[test]" in rendered
    assert "eu/age/mae" not in rendered
    assert "30.0000" in rendered
    assert "12.5000" in rendered
    assert "—" in rendered


def test_configure_logging_failure_restores_root_and_noisy_levels_after_reset(tmp_path: Path) -> None:
    root = logging.getLogger()
    pil_logger = logging.getLogger("PIL")
    saved_root_level = root.level
    saved_pil_level = pil_logger.level
    root_handlers_before = list(root.handlers)
    dir_as_log = tmp_path / "run.log"
    dir_as_log.mkdir()

    root.setLevel(logging.WARNING)
    pil_logger.setLevel(logging.DEBUG)
    try:
        with pytest.raises(IsADirectoryError):
            configure_logging("INFO", log_file=dir_as_log)
    finally:
        reset_logging()

    try:
        assert root.handlers == root_handlers_before
        assert root.level == logging.WARNING
        assert pil_logger.level == logging.DEBUG
    finally:
        root.setLevel(saved_root_level)
        pil_logger.setLevel(saved_pil_level)


def test_reset_logging_preserves_caller_capture_warnings_state(tmp_path: Path) -> None:
    try:
        logging.captureWarnings(False)
        initial_showwarning = warnings.showwarning
        configure_logging("INFO", log_file=tmp_path / "run.log")
        assert warnings.showwarning is not initial_showwarning
        reset_logging()
        assert warnings.showwarning is initial_showwarning

        logging.captureWarnings(True)
        caller_showwarning = warnings.showwarning
        configure_logging("INFO", log_file=tmp_path / "run.log")
        reset_logging()
        assert warnings.showwarning is caller_showwarning

        dir_as_log = tmp_path / "dir_log"
        dir_as_log.mkdir()
        with pytest.raises(IsADirectoryError):
            configure_logging("INFO", log_file=dir_as_log)
        reset_logging()
        assert warnings.showwarning is caller_showwarning
    finally:
        reset_logging()
        logging.captureWarnings(False)
