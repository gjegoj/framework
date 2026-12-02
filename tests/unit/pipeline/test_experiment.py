"""Tests for experiment run orchestration."""

import math
from pathlib import Path

from mlfw.config import ComponentConfig
from mlfw.pipeline import run_experiment
from unit.pipeline.test_build import make_config


def test_run_without_test_split_or_checkpoint_does_not_require_best_checkpoint(tmp_path: Path) -> None:
    result = run_experiment(make_config(tmp_path))

    assert result.best_checkpoint is None
    assert result.run_dir == tmp_path / "run"
    assert result.metrics
    assert all(math.isfinite(value) for value in result.metrics.values())
    assert not any(name.startswith("test/") for name in result.metrics)


def test_run_with_test_split_uses_fitted_weights_when_checkpoint_saves_nothing(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    config.data.split = config.data.split.model_copy(update={"test_size": 0.25})
    config.callbacks["checkpoint"] = ComponentConfig(target="ModelCheckpoint", save_top_k=0)

    result = run_experiment(config)

    assert result.best_checkpoint is None
    assert math.isfinite(result.metrics["test/loss"])
