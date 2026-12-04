"""Tests for experiment run orchestration."""

import logging
import math
from pathlib import Path

import pytest

from mlfw.config import ComponentConfig, load_config
from mlfw.core import ConfigError
from mlfw.pipeline import run_experiment
from unit.pipeline.test_build import make_config


def test_run_without_test_split_or_checkpoint_does_not_require_best_checkpoint(tmp_path: Path) -> None:
    result = run_experiment(make_config(tmp_path))

    assert result.best_checkpoint is None
    assert result.run_dir == tmp_path / "run"
    assert result.metrics
    assert all(math.isfinite(value) for value in result.metrics.values())
    assert not any(name.startswith("test/") for name in result.metrics)

    saved_config = result.run_dir / "config.yaml"
    assert saved_config.is_file()
    assert load_config(saved_config).run.name == "experiment"

    run_log = (result.run_dir / "run.log").read_text(encoding="utf-8")
    assert "Resolved config:" in run_log
    assert "Final metrics:" in run_log
    assert "train/loss:" in run_log


def test_run_with_test_split_uses_fitted_weights_when_checkpoint_saves_nothing(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    config.data.split = config.data.split.model_copy(update={"test_size": 0.25})
    config.callbacks["checkpoint"] = ComponentConfig(target="ModelCheckpoint", save_top_k=0)

    result = run_experiment(config)

    assert result.best_checkpoint is None
    assert math.isfinite(result.metrics["test/loss"])


def test_run_experiment_resets_logging_handlers_after_completion(tmp_path: Path) -> None:
    before = list(logging.getLogger().handlers)

    run_experiment(make_config(tmp_path))

    assert list(logging.getLogger().handlers) == before


def test_run_experiment_allows_overriding_trainer_defaults_and_gradient_clip_val(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    config.training = config.training.model_validate(
        {
            **config.training.model_dump(by_alias=True),
            "gradient_clip_val": 1.0,
            "enable_progress_bar": False,
            "enable_model_summary": False,
        },
    )

    result = run_experiment(config)

    assert math.isfinite(result.metrics["train/loss"])


def test_run_experiment_wraps_invalid_trainer_value_as_config_error(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    config.training = config.training.model_validate(
        {**config.training.model_dump(by_alias=True), "accelerator": "quantum"},
    )

    with pytest.raises(ConfigError, match="Invalid Trainer option"):
        run_experiment(config)
