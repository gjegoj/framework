"""Tracking across real CPU fit and test runs, without a remote service."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any
from unittest.mock import patch

import lightning
import pytest
import torch
from torchmetrics import Metric

from mlfw.config import ComponentConfig, ExperimentConfig, HeadConfig, MetricConfig
from mlfw.core import Category, ComponentCatalog, ConfigError, Curve, ExperimentTracker, FrameworkError, Matrix
from mlfw.models import LinearHead
from mlfw.pipeline import load_builtin_packages, run_experiment
from unit.pipeline.test_build import make_config


class RecordingTracker(ExperimentTracker):
    def __init__(self) -> None:
        self.configs: list[Mapping[str, Any]] = []
        self.scalars: list[tuple[str, float, int]] = []
        self.series: dict[str, tuple[str, str]] = {}
        self.curves: list[tuple[str, str, Curve, int]] = []
        self.matrices: list[tuple[str, Matrix, int]] = []
        self.finishes: list[bool] = []

    def start(self, config: Mapping[str, Any]) -> None:
        self.configs.append(config)

    def log_scalar(self, key: str, value: float, *, step: int, class_series: tuple[str, str] | None = None) -> None:
        self.scalars.append((key, value, step))
        if class_series is not None:
            self.series[key] = class_series

    def log_curve(self, title: str, series: str, curve: Curve, *, step: int) -> None:
        self.curves.append((title, series, curve, step))

    def log_matrix(self, title: str, matrix: Matrix, *, step: int) -> None:
        self.matrices.append((title, matrix, step))

    def finish(self, *, failed: bool) -> None:
        self.finishes.append(failed)

    def points(self, key: str) -> list[tuple[float, int]]:
        return [(value, step) for name, value, step in self.scalars if name == key]


def _track(config: ExperimentConfig, catalog: ComponentCatalog, **destinations: RecordingTracker) -> None:
    catalog.registry(Category.TRACKING).register("record")(lambda name: destinations[name])
    config.tracking = {name: ComponentConfig(target="record", name=name) for name in destinations}


def test_tracking_matches_local_run(tmp_path: Path) -> None:
    catalog = load_builtin_packages(ComponentCatalog())
    config: ExperimentConfig = make_config(tmp_path)
    config.data.split = ComponentConfig(target="random", val_size=0.25, test_size=0.25, seed=0)
    config.training.max_epochs = 2
    config.training = config.training.model_copy(update={"num_sanity_val_steps": 1, "log_every_n_steps": 1})
    config.callbacks["checkpoint"] = ComponentConfig(target="ModelCheckpoint", monitor="val/loss")
    states: list[dict[str, torch.Tensor]] = []

    class CaptureWeights(lightning.Callback):
        def on_fit_start(self, trainer: lightning.Trainer, pl_module: lightning.LightningModule) -> None:
            states.append({key: value.clone() for key, value in pl_module.state_dict().items()})

        def on_fit_end(self, trainer: lightning.Trainer, pl_module: lightning.LightningModule) -> None:
            states.append({key: value.clone() for key, value in pl_module.state_dict().items()})

    catalog.registry(Category.CALLBACKS).register("capture")(CaptureWeights)
    config.callbacks["capture"] = ComponentConfig(target="capture")
    local = run_experiment(config, catalog=catalog)
    config.run.output_dir = tmp_path / "tracked"
    tracker = RecordingTracker()
    _track(config, catalog, team=tracker)
    tracked = run_experiment(config, catalog=catalog)

    assert tracker.configs == [config.model_dump(mode="json", by_alias=True)]
    assert tracker.finishes == [False]
    assert tracked.metrics == local.metrics
    assert tracked.best_checkpoint is not None and local.best_checkpoint is not None
    assert tracked.best_checkpoint.relative_to(tracked.run_dir) == local.best_checkpoint.relative_to(local.run_dir)
    assert tracked.best_checkpoint.parent == tracked.run_dir / "checkpoints"
    assert len(states) == 4
    for before, after in zip(states[:2], states[2:], strict=True):
        torch.testing.assert_close(before, after, rtol=0, atol=0)
    for stage, steps in [("train", [2, 4]), ("val", [2, 4]), ("test", [4])]:
        for suffix in ["loss", "label/loss", "label/accuracy"]:
            key = f"{stage}/{suffix}"
            assert [step for _, step in tracker.points(key)] == steps
            assert tracker.points(key)[-1][0] == local.metrics[key]
    assert len(tracker.scalars) == 15


def test_failed_start_preserves_previous_run(tmp_path: Path) -> None:
    config: ExperimentConfig = make_config(tmp_path)
    catalog = load_builtin_packages(ComponentCatalog())
    config.callbacks["checkpoint"] = ComponentConfig(target="ModelCheckpoint", monitor="val/loss", filename="best")
    previous = run_experiment(config, catalog=catalog)
    assert previous.best_checkpoint is not None
    checkpoint = previous.best_checkpoint.read_bytes()
    path = previous.run_dir / "config.yaml"
    original = path.read_bytes()
    config.run.resume = previous.best_checkpoint
    config.training.optimizer = ComponentConfig(target="SGD", lr=0.1)
    first, second, last = RecordingTracker(), RecordingTracker(), RecordingTracker()
    _track(config, catalog, first=first, team=second, last=last)
    with (
        patch.object(second, "start", side_effect=RuntimeError("denied")),
        patch.object(lightning.Trainer, "fit") as fit,
        pytest.raises(FrameworkError, match=r"tracking.team.*start.*denied"),
    ):
        run_experiment(config, catalog=catalog)
    fit.assert_not_called()
    assert first.finishes == second.finishes == [True]
    assert last.configs == last.finishes == []
    assert path.read_bytes() == original
    assert previous.best_checkpoint.read_bytes() == checkpoint


def test_another_run_saves_its_config_during_startup(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    catalog = load_builtin_packages(ComponentCatalog())
    tracker = RecordingTracker()
    _track(config, catalog, team=tracker)
    path = config.run.output_dir / "config.yaml"
    with (
        patch.object(tracker, "start", side_effect=lambda _: path.write_text("other run")),
        patch.object(lightning.Trainer, "fit") as fit,
        pytest.raises(ConfigError, match="already exists"),
    ):
        run_experiment(config, catalog=catalog)
    fit.assert_not_called()
    assert path.read_text() == "other run"
    assert tracker.finishes == [True]


def _regression_run(tmp_path: Path, catalog: ComponentCatalog) -> ExperimentConfig:
    config: ExperimentConfig = make_config(tmp_path)
    (tmp_path / "data.csv").write_text("feature,label,split\n0,1,train\n0,1,val\n0,1,test\n")
    config.data.split = ComponentConfig(target="column", column="split")

    @catalog.registry(Category.HEADS).register("zero")
    def zero_head(in_features: int, out_features: int) -> LinearHead:
        head = LinearHead(in_features, out_features)
        torch.nn.init.zeros_(head.fc.bias)
        return head

    task = config.tasks["label"]
    task.target = "regression"
    task.target_encoder = ComponentConfig(target="continuous", column="label")
    task.head = HeadConfig(target="zero")
    task.metrics = {"mae": MetricConfig(target="MeanAbsoluteError")}
    config.training.optimizer = ComponentConfig(target="SGD", lr=0.25)
    config.training.scheduler = None
    config.training.max_epochs = 2
    config.training = config.training.model_copy(update={"log_every_n_steps": 1})
    config.callbacks["checkpoint"] = ComponentConfig(
        target="ModelCheckpoint", monitor="val/label/mae", dirpath=tmp_path / "best", filename="weights"
    )
    return config


@pytest.mark.parametrize("failure", ["scalar", "matrix"])
def test_failed_delivery_preserves_best_weights(tmp_path: Path, failure: str) -> None:
    catalog = load_builtin_packages(ComponentCatalog())
    config = _regression_run(tmp_path, catalog)

    @catalog.registry(Category.METRICS).register("outcomes")
    class Outcomes(Metric):
        def update(self, predictions: torch.Tensor, targets: torch.Tensor) -> None:
            pass

        def compute(self) -> Matrix:
            return Matrix(values=torch.eye(2), xaxis="Prediction", yaxis="Target")

    config.tasks["label"].metrics["matrix"] = MetricConfig(target="outcomes")

    class Broken(RecordingTracker):
        def log_matrix(self, title: str, matrix: Matrix, *, step: int) -> None:
            if failure == "matrix" and title == "val/label/matrix" and step == 2:
                raise RuntimeError("offline")
            super().log_matrix(title, matrix, step=step)

        def log_scalar(self, key: str, value: float, *, step: int, class_series: tuple[str, str] | None = None) -> None:
            if failure == "scalar" and key == "val/label/mae" and step == 2:
                raise RuntimeError("offline")
            super().log_scalar(key, value, step=step, class_series=class_series)

    broken, healthy = Broken(), RecordingTracker()
    _track(config, catalog, broken=broken, healthy=healthy)
    with pytest.raises(FrameworkError, match=r"tracking.broken.*offline"):
        run_experiment(config, catalog=catalog)
    assert broken.finishes == [True]
    assert healthy.finishes == [False]
    assert broken.points("test/label/mae") == []
    assert [step for title, _, step in healthy.matrices if title == "val/label/matrix"] == [1, 2]
    assert healthy.matrices[-1][0] == "test/label/matrix"
    assert "test/label/matrix" not in [title for title, _, _ in broken.matrices]
    assert healthy.points("val/label/mae") == [(0.5, 1), (0.25, 2)]
    assert healthy.points("test/label/mae") == [(0.25, 2)]
    saved = torch.load(tmp_path / "best/weights.ckpt", map_location="cpu", weights_only=False)
    assert saved["state_dict"]["model.heads.label.fc.bias"].item() == 0.75
    assert next(iter(saved["callbacks"].values()))["best_model_score"].item() == 0.25


@pytest.mark.parametrize("test_failure", [False, True])
def test_cleanup_attempts_every_destination_and_preserves_run_error(tmp_path: Path, test_failure: bool) -> None:
    catalog = load_builtin_packages(ComponentCatalog())
    config = _regression_run(tmp_path, catalog)
    a, b = RecordingTracker(), RecordingTracker()
    _track(config, catalog, a=a, b=b)
    error = RuntimeError("test failed") if test_failure else None
    with (
        patch.object(lightning.Trainer, "test", side_effect=error),
        patch.object(a, "finish", side_effect=ValueError("cleanup failed")),
        pytest.raises(
            RuntimeError if test_failure else FrameworkError, match="test failed" if error else "cleanup failed"
        ),
    ):
        run_experiment(config, catalog=catalog)
    assert b.finishes == [test_failure]


def test_per_class_series_keep_lightning_keys(tmp_path: Path) -> None:
    catalog = load_builtin_packages(ComponentCatalog())
    config = make_config(tmp_path)
    config.tasks["label"].metrics = {
        "f1": MetricConfig(target="MulticlassF1Score", average="none"),
        "score_0": MetricConfig(target="MulticlassAccuracy"),
    }
    config.callbacks["checkpoint"] = ComponentConfig(target="ModelCheckpoint", monitor="val/label/f1_0")
    tracker = RecordingTracker()
    _track(config, catalog, team=tracker)
    result = run_experiment(config, catalog=catalog)
    assert result.best_checkpoint is not None
    assert "val/label/f1_0" in result.metrics
    assert tracker.series == {
        f"{stage}/label/f1_{i}": (f"{stage}/label/f1", label)
        for stage in ("train", "val")
        for i, label in enumerate(("negative", "positive"))
    }
