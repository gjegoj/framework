"""Tests for experiment run orchestration."""

import logging
import math
from pathlib import Path

import pytest
import torch

from mlfw.config import ComponentConfig, HeadConfig, MetricConfig, SchedulerConfig, format_config_yaml, load_config
from mlfw.core import Category, ComponentCatalog, ConfigError, DataError
from mlfw.models import LinearHead
from mlfw.pipeline import load_builtin_packages, run_experiment
from unit.pipeline.test_build import make_config


def test_checkpoint_uses_independent_binary_thresholds_after_sanity_validation(tmp_path: Path) -> None:
    catalog = load_builtin_packages(ComponentCatalog())

    @catalog.registry(Category.HEADS).register("fixed_logits")
    def fixed_logits(in_features: int, out_features: int) -> LinearHead:
        head = LinearHead(in_features, out_features, bias=False)
        torch.nn.init.ones_(head.fc.weight)
        return head

    config = make_config(tmp_path)
    rows = ["feature,label,split", "0,negative,train", "1,positive,train"]
    for probability, label in [(0.1, "negative"), (0.9, "positive"), (0.6, "positive"), (0.7, "positive")]:
        rows.append(f"{math.log(probability / (1 - probability))},{label},val")
    (tmp_path / "data.csv").write_text("\n".join(rows))
    config.data.split = ComponentConfig(target="column", column="split")
    config.data.loader.batch_size = 2
    task = config.tasks["label"]
    task.target = "binary_classification"
    task.head = HeadConfig(target="fixed_logits")
    task.metrics = {
        "at_50": MetricConfig(target="BinaryAccuracy", threshold=0.5),
        "at_80": MetricConfig(target="BinaryAccuracy", threshold=0.8),
    }
    config.training.optimizer = ComponentConfig(target="SGD", lr=0.0)
    config.training.max_epochs = 2
    config.training.num_sanity_val_steps = 1
    config.callbacks["checkpoint"] = ComponentConfig(
        target="ModelCheckpoint", monitor="val/label/at_80", mode="max", dirpath=tmp_path / "checkpoints"
    )
    path = tmp_path / "thresholds.yaml"
    path.write_text(format_config_yaml(config))
    result = run_experiment(load_config(path), catalog=catalog)
    assert result.metrics["val/label/at_50"] == 1.0
    assert result.metrics["val/label/at_80"] == 0.5
    assert result.best_checkpoint is not None
    checkpoint = torch.load(result.best_checkpoint, map_location="cpu", weights_only=False)
    checkpoint_state = next(iter(checkpoint["callbacks"].values()))
    assert checkpoint_state["best_model_score"].item() == 0.5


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


def test_invalid_declaration_preserves_random_state_and_creates_no_run_directory(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    config.training.optimizer = ComponentConfig(target="SGD", params=[], lr=0.1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(121)
        before = torch.get_rng_state()
        with pytest.raises(ConfigError, match=r"training\.optimizer\.params"):
            run_experiment(config)
        assert torch.equal(torch.get_rng_state(), before)
    assert not config.run.output_dir.exists()


def test_failed_retry_preserves_config_and_checkpoint(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    config.callbacks["checkpoint"] = ComponentConfig(
        target="ModelCheckpoint", dirpath=config.run.output_dir / "checkpoints", filename="best"
    )
    result = run_experiment(config)
    assert result.best_checkpoint is not None
    checkpoint = result.best_checkpoint.read_bytes()
    saved_config = result.run_dir / "config.yaml"
    original = saved_config.read_bytes()
    run_log = result.run_dir / "run.log"
    original_log = run_log.read_bytes()
    assert load_config(saved_config).training.optimizer.extra_kwargs()["lr"] == 0.05

    config.training.optimizer = ComponentConfig(target="SGD", lr=0.1)
    config.tasks["label"].lr = 0.2
    config.training.scheduler = SchedulerConfig(target="OneCycleLR", interval="step", max_lr=0.1)
    with pytest.raises(ConfigError, match=r"training\.scheduler\.max_lr conflicts with tasks\.label\.lr"):
        run_experiment(config)
    assert saved_config.read_bytes() == original
    assert run_log.read_bytes() == original_log

    config.tasks["label"].lr = None
    config.training.scheduler = None
    config.data.source = ComponentConfig(target="table", path=tmp_path / "missing.csv")
    with pytest.raises(DataError, match="does not exist"):
        run_experiment(config)
    assert saved_config.read_bytes() == original
    assert result.best_checkpoint.read_bytes() == checkpoint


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
    assert not (config.run.output_dir / "config.yaml").exists()
