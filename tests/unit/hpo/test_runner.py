"""Unit tests for Optuna resolution, trial monitoring, validate_hpo, and run_trial."""

from __future__ import annotations

import csv
import logging
import sys
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType
from typing import Any

import optuna
import pandas as pd
import pytest
import torch
import yaml
from omegaconf import OmegaConf
from torch import Tensor

from mlfw.config import (
    CategoricalRange,
    ChoiceRange,
    ChoiceVariant,
    ClearmlHpoConfig,
    ComponentConfig,
    FloatRange,
    HpoConfig,
    IntRange,
    ObjectiveConfig,
    format_hpo_yaml,
    load_config,
    load_hpo_config,
)
from mlfw.core import (
    Category,
    ComponentCatalog,
    ConfigError,
    FrameworkError,
    InputEncoder,
    InputInfo,
    Layout,
    Modality,
    TensorInfo,
)
from mlfw.hpo.runner import (
    HpoResult,
    TrialOutcome,
    TrialRecord,
    _build_checkpoint_overrides,
    _import_optuna,
    resolve_optuna_pruner,
    resolve_optuna_sampler,
    run_hpo,
    run_trial,
    validate_hpo,
)
from mlfw.models import Model
from mlfw.pipeline import load_builtin_packages


class _VectorEncoder(InputEncoder):
    def __init__(self, column: str) -> None:
        self.column = column

    def describe(self, name: str) -> InputInfo:
        return InputInfo(name=name, modality=Modality.TEXT)

    def load(self, row: Mapping[str, Any]) -> float:
        return float(row[self.column])

    def encode(self, value: float) -> Tensor:
        return torch.tensor([value], dtype=torch.float32)


class _TinyModel(Model):
    @property
    def feature_info(self) -> dict[str, TensorInfo]:
        return {"pooled": TensorInfo(Layout.GLOBAL, 1)}

    def extract_features(self, inputs: Mapping[str, Any]) -> dict[str, Tensor]:
        return {"pooled": next(iter(inputs.values()))}


def _make_catalog() -> ComponentCatalog:
    catalog = load_builtin_packages(ComponentCatalog())
    catalog.registry(Category.INPUTS).register("vector")(_VectorEncoder)
    catalog.registry(Category.MODELS).register("tiny")(_TinyModel)
    return catalog


class _FakeClearMLLogger:
    def __init__(self) -> None:
        self.single_values: dict[str, float] = {}
        self.scalars: list[tuple[str, str, float, int]] = []
        self.tables: list[dict[str, Any]] = []
        self.histograms: list[dict[str, Any]] = []

    def report_single_value(self, *, name: str, value: float) -> None:
        self.single_values[name] = value

    def report_scalar(self, *, title: str, series: str, value: float, iteration: int) -> None:
        self.scalars.append((title, series, value, iteration))

    def report_table(
        self,
        *,
        title: str,
        series: str,
        iteration: int,
        table_plot: list[list[Any]],
    ) -> None:
        self.tables.append({"title": title, "series": series, "iteration": iteration, "table_plot": table_plot})

    def report_histogram(
        self,
        *,
        title: str,
        series: str,
        iteration: int,
        values: list[float],
        xlabels: list[str],
        xaxis: str,
        yaxis: str,
    ) -> None:
        self.histograms.append(
            {
                "title": title,
                "series": series,
                "iteration": iteration,
                "values": values,
                "xlabels": xlabels,
                "xaxis": xaxis,
                "yaxis": yaxis,
            }
        )


class _FakeClearMLTask:
    def __init__(
        self,
        task_id: str,
        init_kwargs: dict[str, Any],
        on_close: Any,
        *,
        created_via: str = "init",
        events: list[tuple[str, str]] | None = None,
    ) -> None:
        self.id = task_id
        self.init_kwargs = init_kwargs
        self._on_close = on_close
        self.created_via = created_via
        self._events = events if events is not None else []
        self.logger = _FakeClearMLLogger()
        self.param_dicts: list[dict[str, Any]] = []
        self.parameter_snapshots: list[dict[str, Any]] = []
        self._parameters: dict[str, Any] = {}
        self.added_tags: list[str] = []
        self.stopped_messages: list[str] = []
        self.uploaded_artifacts: list[str] = []
        self.connected_configs: list[str] = []
        self.started_calls: list[bool] = []
        self.started = False
        self.archived = False
        self.completed = False
        self.failed = False
        self.closed = False
        self.flushed = False
        self.flush_count = 0
        self.finish_count = 0
        self._output_uri: str | bool = ""

    @property
    def output_uri(self) -> str | bool:
        return self._output_uri

    @output_uri.setter
    def output_uri(self, value: str | bool) -> None:
        self._output_uri = value

    def get_output_log_web_page(self) -> str:
        return f"https://example.invalid/tasks/{self.id}"

    def get_archived(self) -> bool:
        return self.archived

    def get_parameters(self) -> dict[str, Any]:
        return dict(self._parameters)

    def set_parameters(self, parameters: dict[str, Any]) -> None:
        snapshot = dict(parameters)
        self._parameters = snapshot
        self.parameter_snapshots.append(snapshot)

    def set_parameters_as_dict(self, parameters: dict[str, Any]) -> None:
        self.param_dicts.append(parameters)
        self._parameters.update(parameters)

    def set_user_properties(self, **kwargs: Any) -> None:
        _ = kwargs

    def get_logger(self) -> _FakeClearMLLogger:
        return self.logger

    def get_reported_scalars(self) -> dict[str, dict[str, dict[str, list[Any]]]]:
        reported: dict[str, dict[str, dict[str, list[Any]]]] = {}
        for title, series, value, iteration in self.logger.scalars:
            entry = reported.setdefault(title, {}).setdefault(series, {"x": [], "y": []})
            entry["x"].append(iteration)
            entry["y"].append(value)
        return reported

    def connect_configuration(self, path: Path, name: str) -> None:
        _ = path
        self.connected_configs.append(name)

    def upload_artifact(self, *, name: str, artifact_object: Path, wait_on_upload: bool) -> bool:
        _ = (artifact_object, wait_on_upload)
        self.uploaded_artifacts.append(name)
        return True

    def add_tags(self, tags: list[str]) -> None:
        self.added_tags.extend(tags)

    def mark_started(self, *, force: bool = False) -> None:
        self.started = True
        self.started_calls.append(force)
        self._events.append(("mark_started", self.id))

    def flush(self, *, wait_for_uploads: bool) -> None:
        _ = wait_for_uploads
        self.flushed = True
        self.flush_count += 1
        self._events.append(("flush", self.id))

    def mark_stopped(self, *, force: bool = False, status_message: str | None = None) -> None:
        _ = force
        if status_message is not None:
            self.stopped_messages.append(status_message)
        self.finish_count += 1
        self._events.append(("mark_stopped", self.id))

    def mark_completed(self, *, ignore_errors: bool) -> None:
        _ = ignore_errors
        self.completed = True
        self.finish_count += 1
        self._events.append(("mark_completed", self.id))

    def mark_failed(self, *, ignore_errors: bool) -> None:
        _ = ignore_errors
        self.failed = True
        self.finish_count += 1
        self._events.append(("mark_failed", self.id))

    def close(self) -> None:
        self.closed = True
        self._events.append(("close", self.id))
        self._on_close(self)


def _install_fake_clearml(
    monkeypatch: pytest.MonkeyPatch,
    *,
    offline: bool = True,
    events: list[tuple[str, str]] | None = None,
) -> list[_FakeClearMLTask]:
    created: list[_FakeClearMLTask] = []
    by_id: dict[str, _FakeClearMLTask] = {}
    active: list[_FakeClearMLTask] = []
    event_log = events if events is not None else []

    def _on_close(task: _FakeClearMLTask) -> None:
        if active and active[-1] is task:
            active.pop()

    class _FakeTaskTypes:
        optimizer = "optimizer"
        training = "training"

    class _FakeTaskClass:
        TaskTypes = _FakeTaskTypes

        @staticmethod
        def current_task() -> _FakeClearMLTask | None:
            return active[-1] if active else None

        @staticmethod
        def set_random_seed(seed: int | None) -> None:
            _ = seed

        @staticmethod
        def is_offline() -> bool:
            return offline

        @staticmethod
        def create(**kwargs: Any) -> _FakeClearMLTask:
            task = _FakeClearMLTask(
                f"fake-task-{len(created)}",
                kwargs,
                _on_close,
                created_via="create",
                events=event_log,
            )
            created.append(task)
            by_id[task.id] = task
            event_log.append(("create", task.id))
            return task

        @staticmethod
        def get_task(*, task_id: str) -> _FakeClearMLTask:
            if task_id not in by_id:
                raise ValueError(f"Unknown task_id: {task_id}")
            return by_id[task_id]

        @staticmethod
        def init(**kwargs: Any) -> _FakeClearMLTask:
            if active:
                raise RuntimeError("ClearML already has an active task")
            task = _FakeClearMLTask(
                f"fake-task-{len(created)}",
                kwargs,
                _on_close,
                created_via="init",
                events=event_log,
            )
            created.append(task)
            by_id[task.id] = task
            active.append(task)
            event_log.append(("init", task.id))
            return task

    fake_module = ModuleType("clearml")
    fake_module.Task = _FakeTaskClass  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "clearml", fake_module)
    return created


def _write_base_experiment(
    tmp_path: Path,
    *,
    max_epochs: int = 3,
    callbacks: dict[str, Any] | None = None,
    tracking: dict[str, Any] | None = None,
    export: dict[str, Any] | None = None,
    extra_metrics: dict[str, Any] | None = None,
    extra_training: dict[str, Any] | None = None,
) -> Path:
    csv_path = tmp_path / "data.csv"
    pd.DataFrame(
        {
            "feature": [-2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0] * 2,
            "label": ["negative"] * 8 + ["positive"] * 8,
        }
    ).to_csv(csv_path, index=False)

    metrics: dict[str, Any] = {
        "acc": {"_target_": "MulticlassAccuracy"},
        "per_class_f1": {"_target_": "MulticlassF1Score", "average": "none"},
    }
    if extra_metrics is not None:
        metrics.update(extra_metrics)

    training: dict[str, Any] = {
        "optimizer": {"_target_": "torch.optim.SGD", "lr": 0.1},
        "max_epochs": max_epochs,
        "accelerator": "cpu",
        "devices": 1,
        "logger": None,
        "deterministic": True,
    }
    training.pop("logger")
    if extra_training is not None:
        training.update(extra_training)

    cfg: dict[str, Any] = {
        "run": {
            "project": "demo",
            "name": "base-run",
            "seed": 42,
            "output_dir": str(tmp_path / "base-out"),
            "test": True,
        },
        "model": {"_target_": "tiny"},
        "data": {
            "source": {"_target_": "table", "path": str(csv_path)},
            "split": {"_target_": "random", "val_size": 0.25, "test_size": 0.25, "seed": 0},
            "inputs": {"x": {"_target_": "vector", "column": "feature"}},
            "loader": {"batch_size": 4, "num_workers": 0, "pin_memory": False},
        },
        "tasks": {
            "label": {
                "_target_": "classification",
                "target_encoder": {"_target_": "label", "column": "label", "classes": ["negative", "positive"]},
                "head": {"_target_": "linear", "source": "pooled"},
                "loss": {"_target_": "CrossEntropyLoss"},
                "metrics": metrics,
            }
        },
        "training": training,
        "callbacks": callbacks or {},
        "tracking": tracking or {},
        "export": export or {},
    }
    base_path = tmp_path / "base.yaml"
    base_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return base_path


class _RecordingTrial:
    def __init__(self, *, prune_at: int | None = None) -> None:
        self.prune_at = prune_at
        self.reports: list[tuple[float, int]] = []
        self.should_prune_calls = 0

    def report(self, value: float, step: int) -> None:
        self.reports.append((value, step))

    def should_prune(self) -> bool:
        self.should_prune_calls += 1
        if self.prune_at is None:
            return False
        return bool(self.reports) and self.reports[-1][1] >= self.prune_at


def test_import_optuna_missing_raises_config_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "optuna", None)
    with pytest.raises(ConfigError, match=r"uv sync --extra hpo.*mlfw\[hpo\]"):
        _import_optuna()


def test_validate_hpo_checks_sampler_pruner_grid_and_all_choice_branches(tmp_path: Path) -> None:
    base_path = _write_base_experiment(tmp_path)
    catalog = _make_catalog()

    # Valid GridSampler config with explicit step on float and n_trials=None.
    grid_cfg = HpoConfig(
        name="grid-study",
        base_config=base_path,
        objective=ObjectiveConfig(metric="val/label/acc", direction="maximize"),
        sampler=ComponentConfig(target="GridSampler"),
        pruner=None,
        search_space={
            "training.optimizer.lr": FloatRange(type="float", low=0.05, high=0.1, step=0.05),
            "data.loader.batch_size": IntRange(type="int", low=2, high=4, step=2),
        },
    )
    resolved_catalog = validate_hpo(grid_cfg, catalog=catalog)
    assert resolved_catalog is catalog

    sampler, grid_size = resolve_optuna_sampler(grid_cfg.sampler, grid_cfg.search_space)
    assert isinstance(sampler, optuna.samplers.GridSampler)
    assert grid_size == 4
    assert isinstance(resolve_optuna_pruner(None), optuna.pruners.NopPruner)

    # Missing base_config fails fast.
    missing_base = grid_cfg.model_copy(update={"base_config": tmp_path / "missing.yaml"})
    with pytest.raises(ConfigError, match="not found"):
        validate_hpo(missing_base, catalog=catalog)

    # Unknown sampler target and bad kwargs fail with ConfigError.
    bad_sampler = grid_cfg.model_copy(update={"sampler": ComponentConfig(target="NoSuchSampler")})
    with pytest.raises(ConfigError, match="NoSuchSampler"):
        validate_hpo(bad_sampler, catalog=catalog)

    bad_sampler_kw = grid_cfg.model_copy(update={"sampler": ComponentConfig(target="TPESampler", unknown_arg=1)})
    with pytest.raises(ConfigError, match="unknown_arg"):
        validate_hpo(bad_sampler_kw, catalog=catalog)

    # GridSampler rejects continuous float without step.
    bad_grid = grid_cfg.model_copy(
        update={
            "search_space": {
                "training.optimizer.lr": FloatRange(type="float", low=0.01, high=0.1),
            }
        }
    )
    with pytest.raises(ConfigError, match="step"):
        validate_hpo(bad_grid, catalog=catalog)

    # Explicit search_space kwarg on GridSampler is rejected instead of crashing.
    dup_grid = grid_cfg.model_copy(update={"sampler": ComponentConfig(target="GridSampler", search_space={"a": [1]})})
    with pytest.raises(ConfigError, match="search_space"):
        validate_hpo(dup_grid, catalog=catalog)

    # Unknown pruner target and bad kwargs fail with ConfigError.
    bad_pruner = grid_cfg.model_copy(
        update={
            "sampler": ComponentConfig(target="TPESampler", seed=1),
            "pruner": ComponentConfig(target="NoSuchPruner"),
        }
    )
    with pytest.raises(ConfigError, match="NoSuchPruner"):
        validate_hpo(bad_pruner, catalog=catalog)

    bad_pruner_kw = grid_cfg.model_copy(
        update={
            "sampler": ComponentConfig(target="TPESampler", seed=1),
            "pruner": ComponentConfig(target="MedianPruner", bad_kw=9),
        }
    )
    with pytest.raises(ConfigError, match="bad_kw"):
        validate_hpo(bad_pruner_kw, catalog=catalog)

    # Dotted Python path sampler/pruner resolution works.
    dotted_sampler, dotted_size = resolve_optuna_sampler(
        ComponentConfig(target="optuna.samplers.RandomSampler", seed=7),
        grid_cfg.search_space,
    )
    assert isinstance(dotted_sampler, optuna.samplers.RandomSampler)
    assert dotted_size is None
    assert isinstance(
        resolve_optuna_pruner(ComponentConfig(target="optuna.pruners.MedianPruner", n_startup_trials=2)),
        optuna.pruners.MedianPruner,
    )

    # Choice branch that drops the objective metric fails validation.
    bad_branch_cfg = HpoConfig(
        name="branch-study",
        base_config=base_path,
        objective=ObjectiveConfig(metric="val/label/acc", direction="maximize"),
        overrides={"training.max_epochs": 2},
        search_space={
            "branch": ChoiceRange(
                type="choice",
                variants={
                    "keep": ChoiceVariant(overrides={}),
                    "drop": ChoiceVariant(overrides={"tasks.label.metrics": {}}),
                },
            ),
            "mode": CategoricalRange(type="categorical", choices=[True, False]),
        },
    )
    # Note: OmegaConf merges empty dict, so test removing the metric explicitly via null override.
    bad_branch_cfg = bad_branch_cfg.model_copy(
        update={
            "search_space": {
                "branch": ChoiceRange(
                    type="choice",
                    variants={
                        "keep": ChoiceVariant(overrides={}),
                        "drop": ChoiceVariant(overrides={"tasks.label.metrics.acc": None}),
                    },
                ),
            }
        }
    )
    with pytest.raises(ConfigError, match=r"val/label/acc"):
        validate_hpo(bad_branch_cfg, catalog=catalog)

    # Missing task weight makes val/loss invalid.
    zero_weight_cfg = HpoConfig(
        name="loss-study",
        base_config=base_path,
        objective=ObjectiveConfig(metric="val/loss", direction="minimize"),
        overrides={"tasks.label.weight": 0.0},
        search_space={"training.optimizer.lr": FloatRange(type="float", low=0.01, high=0.1)},
    )
    with pytest.raises(ConfigError, match=r"val/loss"):
        validate_hpo(zero_weight_cfg, catalog=catalog)


def test_build_checkpoint_overrides_handles_zero_one_and_multiple_checkpoints(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # 0 checkpoints + keep_checkpoints="best" -> warns once and returns [].
    with caplog.at_level(logging.WARNING):
        result_zero = _build_checkpoint_overrides(
            {"callbacks": {}},
            keep_checkpoints="best",
            metric="val/label/acc",
            direction="maximize",
        )
    assert result_zero == []
    assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 1

    # 0 checkpoints + keep_checkpoints="all" -> no warning, returns [].
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert (
            _build_checkpoint_overrides(
                {"callbacks": {}},
                keep_checkpoints="all",
                metric="val/loss",
                direction="minimize",
            )
            == []
        )
    assert not caplog.records

    # 1 tracking checkpoint -> realigns monitor/mode and isolates dirpath.
    one_raw = {
        "callbacks": {
            "best": {
                "_target_": "ModelCheckpoint",
                "monitor": "val/loss",
                "mode": "min",
                "dirpath": "/shared/ckpts",
            }
        }
    }
    one_overrides = _build_checkpoint_overrides(
        one_raw,
        keep_checkpoints="best",
        metric="val/label/acc",
        direction="maximize",
    )
    merged_one = OmegaConf.to_container(
        OmegaConf.merge(
            OmegaConf.create({"run": {"output_dir": "/tmp/t0"}, **one_raw}),
            OmegaConf.from_dotlist(one_overrides),
        ),
        resolve=True,
    )
    assert isinstance(merged_one, dict)
    best_one = merged_one["callbacks"]["best"]
    assert best_one["dirpath"] == "/tmp/t0/checkpoints"
    assert best_one["monitor"] == "val/label/acc"
    assert best_one["mode"] == "max"

    # 2 checkpoints (1 tracking + 1 last with save_top_k=0) -> realigns only the tracking one, isolates both dirpaths.
    two_raw = {
        "callbacks": {
            "best": {
                "_target_": "lightning.pytorch.callbacks.ModelCheckpoint",
                "monitor": "val/loss",
                "mode": "min",
                "save_top_k": 1,
            },
            "last": {
                "_target_": "ModelCheckpoint",
                "save_top_k": 0,
                "save_last": True,
            },
            "skipped": None,
        }
    }
    two_overrides = _build_checkpoint_overrides(
        two_raw,
        keep_checkpoints="best",
        metric="val/label/f1",
        direction="maximize",
    )
    merged_two = OmegaConf.to_container(
        OmegaConf.merge(
            OmegaConf.create(
                {
                    "run": {"output_dir": "/tmp/t1"},
                    "callbacks": {"best": two_raw["callbacks"]["best"], "last": two_raw["callbacks"]["last"]},
                }
            ),
            OmegaConf.from_dotlist(two_overrides),
        ),
        resolve=True,
    )
    assert isinstance(merged_two, dict)
    assert merged_two["callbacks"]["best"]["dirpath"] == "/tmp/t1/checkpoints"
    assert merged_two["callbacks"]["best"]["monitor"] == "val/label/f1"
    assert merged_two["callbacks"]["best"]["mode"] == "max"
    assert merged_two["callbacks"]["last"]["dirpath"] == "/tmp/t1/checkpoints"
    assert "monitor" not in merged_two["callbacks"]["last"]

    # keep_checkpoints="none" disables every ModelCheckpoint via null.
    assert _build_checkpoint_overrides(
        two_raw,
        keep_checkpoints="none",
        metric="val/label/f1",
        direction="maximize",
    ) == ["callbacks.best=null", "callbacks.last=null"]


def test_run_trial_reports_best_epoch_and_logs_summary_without_affecting_run_test_false(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tasks = _install_fake_clearml(monkeypatch)
    base_path = _write_base_experiment(
        tmp_path,
        max_epochs=2,
        callbacks={
            "best": {
                "_target_": "ModelCheckpoint",
                "monitor": "val/loss",
                "mode": "min",
                "dirpath": str(tmp_path / "shared-ckpts"),
            }
        },
        tracking={
            "clearml": {
                "_target_": "clearml",
                "project_name": "base-proj",
                "task_name": "base-task",
                "tags": ["base", "lr=${training.optimizer.lr}"],
            }
        },
        export={"onnx": {"_target_": "onnx"}},
    )
    trial = _RecordingTrial()
    trial_dir = tmp_path / "study" / "trial_0"
    outcome = run_trial(
        trial,
        base_config=base_path,
        overrides=["training.optimizer.lr=0.2"],
        sampled_params={"training.optimizer.lr": 0.2},
        metric="val/label/acc",
        direction="maximize",
        run_name="demo-t0",
        output_dir=trial_dir,
        keep_checkpoints="best",
        clearml_project="hpo-proj",
        clearml_tags=("study:demo",),
        catalog=_make_catalog(),
    )

    assert isinstance(outcome, TrialOutcome)
    assert outcome.value is not None
    assert outcome.best_epoch in {0, 1}
    assert outcome.pruned is False
    assert outcome.stop_reason is None
    assert outcome.run_dir == trial_dir
    assert outcome.clearml_task_id == "fake-task-0"
    assert outcome.best_checkpoint is not None
    assert outcome.best_checkpoint.parent == trial_dir / "checkpoints"
    assert len(trial.reports) == 2

    # Base config export was cleared without failing validation.
    saved_cfg = yaml.safe_load((trial_dir / "config.yaml").read_text(encoding="utf-8"))
    assert saved_cfg["export"] == {}
    assert saved_cfg["run"]["test"] is False
    assert saved_cfg["callbacks"]["best"]["monitor"] == "val/label/acc"
    assert saved_cfg["callbacks"]["best"]["mode"] == "max"

    # ClearML task received preserved + appended tags, hpo params, and best val summary.
    assert len(tasks) == 1
    task = tasks[0]
    assert task.init_kwargs["project_name"] == "hpo-proj"
    assert task.init_kwargs["task_name"] == "demo-t0"
    assert task.init_kwargs["tags"] == ["base", "lr=0.2", "hpo", "study:demo"]
    assert any(p.get("hpo") == {"training.optimizer.lr": 0.2} for p in task.param_dicts)
    assert task.logger.single_values["hpo/objective"] == pytest.approx(outcome.value)
    assert "label/acc" in task.logger.single_values
    assert not any("per_class_f1" in key for key in task.logger.single_values)
    assert not any(key.startswith("val/") for key in task.logger.single_values)
    assert task.completed is True
    assert task.stopped_messages == []


def test_run_trial_prunes_cleanly_via_should_stop_and_marks_clearml_aborted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tasks = _install_fake_clearml(monkeypatch)
    base_path = _write_base_experiment(
        tmp_path,
        max_epochs=4,
        tracking={
            "clearml": {
                "_target_": "clearml",
                "project_name": "base-proj",
                "task_name": "base-task",
            }
        },
    )
    trial = _RecordingTrial(prune_at=0)
    trial_dir = tmp_path / "study" / "pruned_0"
    outcome = run_trial(
        trial,
        base_config=base_path,
        overrides=[],
        sampled_params={"training.optimizer.lr": 0.1},
        metric="val/loss",
        direction="minimize",
        run_name="pruned-t0",
        output_dir=trial_dir,
        clearml_tags=("study:prune-demo",),
        catalog=_make_catalog(),
    )

    assert outcome.pruned is True
    assert outcome.stop_reason == "pruned_at_epoch_0"
    assert outcome.best_epoch == 0
    assert outcome.value is not None
    assert len(trial.reports) == 1
    assert outcome.clearml_task_id == "fake-task-0"

    assert len(tasks) == 1
    task = tasks[0]
    assert "pruned" in task.added_tags
    assert task.stopped_messages == ["pruned_at_epoch_0"]
    assert task.completed is False
    assert task.failed is False
    assert task.closed is True


def test_run_trial_handles_non_finite_metric_as_pruned(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tasks = _install_fake_clearml(monkeypatch)
    catalog = _make_catalog()

    class _NanLoss(torch.nn.Module):
        def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
            _ = targets
            return logits.sum() * 0.0 + float("nan")

    catalog.registry(Category.LOSSES).register("nan_loss")(_NanLoss)
    base_path = _write_base_experiment(
        tmp_path,
        max_epochs=3,
        tracking={
            "clearml": {
                "_target_": "clearml",
                "project_name": "base-proj",
                "task_name": "base-task",
            }
        },
    )
    trial = _RecordingTrial()
    trial_dir = tmp_path / "study" / "nan_0"
    outcome = run_trial(
        trial,
        base_config=base_path,
        overrides=["tasks.label.loss._target_=nan_loss"],
        sampled_params={"training.optimizer.lr": 0.1},
        metric="val/loss",
        direction="minimize",
        run_name="nan-t0",
        output_dir=trial_dir,
        catalog=catalog,
    )

    assert outcome.pruned is True
    assert outcome.stop_reason == "non_finite_metric"
    assert outcome.value is None
    assert outcome.best_epoch is None
    assert trial.reports == []
    assert outcome.clearml_task_id == "fake-task-0"

    assert len(tasks) == 1
    task = tasks[0]
    assert "pruned" in task.added_tags
    assert task.stopped_messages == ["non_finite_metric"]
    assert task.failed is False
    assert task.completed is False


def test_run_trial_fails_fast_on_missing_metric_and_zero_val_epochs(tmp_path: Path) -> None:
    base_path = _write_base_experiment(tmp_path, max_epochs=2)
    catalog = _make_catalog()

    # Missing objective metric lists available val/* keys.
    with pytest.raises(ConfigError, match=r"val/label/does_not_exist.*val/label/acc.*val/loss"):
        run_trial(
            _RecordingTrial(),
            base_config=base_path,
            overrides=[],
            sampled_params={},
            metric="val/label/does_not_exist",
            direction="maximize",
            run_name="missing-metric",
            output_dir=tmp_path / "missing-metric",
            catalog=catalog,
        )

    # Zero validation epochs (limit_val_batches=0) raises ConfigError instead of returning None.
    with pytest.raises(ConfigError, match="no validation reading"):
        run_trial(
            _RecordingTrial(),
            base_config=base_path,
            overrides=["training.limit_val_batches=0"],
            sampled_params={},
            metric="val/loss",
            direction="minimize",
            run_name="zero-val",
            output_dir=tmp_path / "zero-val",
            catalog=catalog,
        )


def test_run_trial_enforces_export_disable_and_checkpoint_isolation_after_user_overrides(tmp_path: Path) -> None:
    base_path = _write_base_experiment(
        tmp_path,
        max_epochs=1,
        callbacks={
            "best": {
                "_target_": "ModelCheckpoint",
                "monitor": "val/loss",
                "mode": "min",
                "dirpath": str(tmp_path / "shared-ckpts"),
            }
        },
    )
    catalog = _make_catalog()

    # (a) Export introduced via fixed_overrides + (b) keep_checkpoints="none" with field override on base checkpoint.
    none_dir = tmp_path / "study" / "enforced_none"
    none_outcome = run_trial(
        _RecordingTrial(),
        base_config=base_path,
        overrides=["callbacks.best.every_n_epochs=2"],
        fixed_overrides=["export.onnx._target_=onnx"],
        sampled_params={},
        metric="val/loss",
        direction="minimize",
        run_name="enforced-none",
        output_dir=none_dir,
        keep_checkpoints="none",
        catalog=catalog,
    )
    saved_none = yaml.safe_load((none_dir / "config.yaml").read_text(encoding="utf-8"))
    assert saved_none["export"] == {}
    assert "best" not in saved_none["callbacks"]
    assert none_outcome.best_checkpoint is None

    # (c) keep_checkpoints="best" with user dirpath override + export introduced via sampled overrides.
    best_dir = tmp_path / "study" / "enforced_best"
    escaped_dir = tmp_path / "escaped-ckpts"
    best_outcome = run_trial(
        _RecordingTrial(),
        base_config=base_path,
        overrides=[f"callbacks.best.dirpath={escaped_dir}", "export.onnx._target_=onnx"],
        sampled_params={},
        metric="val/loss",
        direction="minimize",
        run_name="enforced-best",
        output_dir=best_dir,
        keep_checkpoints="best",
        catalog=catalog,
    )
    saved_best = yaml.safe_load((best_dir / "config.yaml").read_text(encoding="utf-8"))
    assert saved_best["export"] == {}
    assert best_outcome.best_checkpoint is not None
    assert best_outcome.best_checkpoint.parent == best_dir / "checkpoints"
    assert not escaped_dir.exists()


def test_run_hpo_end_to_end_writes_artifacts_and_clean_best_config(tmp_path: Path) -> None:
    base_path = _write_base_experiment(
        tmp_path,
        max_epochs=2,
        callbacks={
            "best": {
                "_target_": "ModelCheckpoint",
                "monitor": "val/loss",
                "mode": "min",
                "dirpath": str(tmp_path / "shared-ckpts"),
            }
        },
        export={"onnx": {"_target_": "onnx"}},
    )
    study_dir = tmp_path / "study-e2e"
    cfg = HpoConfig(
        name="demo-grid",
        base_config=base_path,
        output_dir=study_dir,
        objective=ObjectiveConfig(metric="val/loss", direction="minimize"),
        n_trials=None,
        keep_checkpoints="best",
        sampler=ComponentConfig(target="GridSampler"),
        pruner=None,
        search_space={
            "training.optimizer.lr": FloatRange(type="float", low=0.05, high=0.1, step=0.05),
            "data.loader.batch_size": IntRange(type="int", low=2, high=4, step=2),
        },
    )
    result = run_hpo(cfg, catalog=_make_catalog())

    assert isinstance(result, HpoResult)
    assert result.study_dir == study_dir
    assert result.study_db == study_dir / "study.db"
    assert result.trials_csv == study_dir / "trials.csv"
    assert result.best_config_path == study_dir / "best_config.yaml"
    assert result.summary_task_id is None
    assert result.study_db.is_file()
    assert result.trials_csv.is_file()
    assert result.best_config_path is not None and result.best_config_path.is_file()
    assert (study_dir / "hpo.yaml").is_file()
    assert not (study_dir / "trials.csv.tmp").exists()

    assert result.counts == {"complete": 4, "pruned": 0, "failed": 0}
    assert len(result.trials) == 4
    assert all(isinstance(record, TrialRecord) for record in result.trials)
    assert result.best_trial_number is not None
    assert result.best_value is not None

    # Clean best_config.yaml preserves run.test, export, and base output_dir without HPO overrides.
    best_loaded = load_config(result.best_config_path)
    assert best_loaded.run.name == "demo-grid-best"
    assert best_loaded.run.test is True
    assert "onnx" in best_loaded.export
    assert "trials" not in best_loaded.run.output_dir.parts

    # Only the best trial keeps its checkpoints/ directory.
    best_name = f"trial-{result.best_trial_number:03d}"
    for idx in range(4):
        ckpt_dir = study_dir / "trials" / f"trial-{idx:03d}" / "checkpoints"
        if f"trial-{idx:03d}" == best_name:
            assert ckpt_dir.is_dir()
        else:
            assert not ckpt_dir.exists()

    # trials.csv contains all 4 trials and param columns.
    with result.trials_csv.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4
    assert {int(row["number"]) for row in rows} == {0, 1, 2, 3}
    assert "param.training.optimizer.lr" in rows[0]
    assert "param.data.loader.batch_size" in rows[0]


def _assert_resume_guards(
    base_cfg: HpoConfig,
    catalog: ComponentCatalog,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with pytest.raises(ConfigError, match="metric"):
        run_hpo(
            base_cfg.model_copy(update={"objective": ObjectiveConfig(metric="val/label/acc", direction="minimize")}),
            catalog=catalog,
        )
    with pytest.raises(ConfigError, match="direction"):
        run_hpo(
            base_cfg.model_copy(update={"objective": ObjectiveConfig(metric="val/loss", direction="maximize")}),
            catalog=catalog,
        )
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        run_hpo(
            base_cfg.model_copy(
                update={
                    "timeout_minutes": 30.0,
                    "keep_checkpoints": "all",
                    "max_consecutive_failures": 10,
                    "clearml": ClearmlHpoConfig(summary=False),
                }
            ),
            catalog=catalog,
        )
    assert not [r for r in caplog.records if r.levelno == logging.WARNING]


def test_run_hpo_resume_budget_and_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    base_path = _write_base_experiment(tmp_path, max_epochs=1)
    catalog = _make_catalog()
    study_dir = tmp_path / "study-resume"

    def _scripted_outcome(
        index: int, value: float, *, pruned: bool = False, stop_reason: str | None = None
    ) -> TrialOutcome:
        return TrialOutcome(
            value=value,
            best_epoch=0,
            pruned=pruned,
            stop_reason=stop_reason,
            run_dir=study_dir / "trials" / f"trial-{index:03d}",
            clearml_task_id=None,
            best_checkpoint=None,
        )

    # Script trial outcomes: trial 0 = best (0.10), trial 1 = pruned (0.50), trial 2 = FAIL, trial 3 = worse (0.80).
    script: list[TrialOutcome | Exception] = [
        _scripted_outcome(0, 0.10),
        _scripted_outcome(1, 0.50, pruned=True, stop_reason="pruned_at_epoch_0"),
        RuntimeError("transient failure"),
        _scripted_outcome(3, 0.80),
    ]
    calls: list[str] = []

    def _fake_run_trial(trial: Any, **kwargs: Any) -> TrialOutcome:
        _ = trial
        calls.append(str(kwargs["run_name"]))
        step = script[len(calls) - 1]
        if isinstance(step, Exception):
            raise step
        return step

    monkeypatch.setattr("mlfw.hpo.runner.run_trial", _fake_run_trial)

    base_cfg = HpoConfig(
        name="resume-study",
        base_config=base_path,
        output_dir=study_dir,
        objective=ObjectiveConfig(metric="val/loss", direction="minimize"),
        n_trials=2,
        sampler=ComponentConfig(target="TPESampler", seed=0),
        pruner=None,
        search_space={"training.optimizer.lr": FloatRange(type="float", low=0.01, high=0.5, log=True)},
    )
    res1 = run_hpo(base_cfg, catalog=catalog)
    assert res1.counts == {"complete": 1, "pruned": 1, "failed": 0}
    assert res1.best_trial_number == 0
    assert res1.best_value == pytest.approx(0.10)
    assert res1.best_config_path is not None
    best_lr_run1 = load_config(res1.best_config_path).training.optimizer.model_dump(by_alias=True)["lr"]

    # Re-running with same n_trials=2 (even via relative base_config) is an idempotent no-op with no warnings.
    monkeypatch.chdir(tmp_path)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        res_noop = run_hpo(base_cfg.model_copy(update={"base_config": Path("base.yaml")}), catalog=catalog)
    assert len(calls) == 2
    assert res_noop.counts == {"complete": 1, "pruned": 1, "failed": 0}
    assert not [r for r in caplog.records if r.levelno == logging.WARNING]

    _assert_resume_guards(base_cfg, catalog, caplog)

    # Increasing n_trials to 3 runs trial-002 (FAIL, not counted toward COMPLETE+PRUNED) and trial-003 (COMPLETE).
    # Also change search_space and overrides to verify warning is logged.
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        res2 = run_hpo(
            base_cfg.model_copy(
                update={
                    "n_trials": 3,
                    "overrides": {"training.max_epochs": 1},
                    "search_space": {"training.optimizer.lr": FloatRange(type="float", low=0.02, high=0.5, log=True)},
                }
            ),
            catalog=catalog,
        )
    warnings = [r.message for r in caplog.records if r.levelno == logging.WARNING]
    assert any("overrides" in msg for msg in warnings)
    assert any("search_space" in msg for msg in warnings)

    assert len(calls) == 4
    assert res2.counts == {"complete": 2, "pruned": 1, "failed": 1}
    # Trial 0 from run 1 is still the best, and best_config.yaml must still reflect trial 0.
    assert res2.best_trial_number == 0
    assert res2.best_value == pytest.approx(0.10)
    assert res2.best_config_path is not None
    best_lr_run2 = load_config(res2.best_config_path).training.optimizer.model_dump(by_alias=True)["lr"]
    assert best_lr_run2 == pytest.approx(best_lr_run1)

    # trials.csv persists mixed COMPLETE / PRUNED / FAIL rows and failure_reason cleanly.
    with res2.trials_csv.open(encoding="utf-8", newline="") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert [row["state"] for row in csv_rows] == ["COMPLETE", "PRUNED", "FAIL", "COMPLETE"]
    assert "RuntimeError: transient failure" in csv_rows[2]["failure_reason"]
    assert csv_rows[1]["stop_reason"] == "pruned_at_epoch_0"

    # hpo.yaml stores resolved absolute base_config so relative Python callers do not warn on resume.
    saved_hpo = yaml.safe_load((study_dir / "hpo.yaml").read_text(encoding="utf-8"))
    assert Path(saved_hpo["base_config"]).is_absolute()
    assert Path(saved_hpo["base_config"]) == base_path.resolve()


def test_run_hpo_handles_oom_max_consecutive_failures_and_writes_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tasks = _install_fake_clearml(monkeypatch)
    base_path = _write_base_experiment(
        tmp_path,
        max_epochs=1,
        tracking={"clearml": {"_target_": "clearml", "project_name": "proj", "task_name": "base"}},
    )
    catalog = _make_catalog()
    study_dir = tmp_path / "study-oom"

    # Also simulate ClearML task creation & cleanup on trial failure (just like trainer_session does).
    clearml_mod: Any = sys.modules["clearml"]

    errors = [torch.OutOfMemoryError("CUDA out of memory"), RuntimeError("boom")]

    def _failing_run_trial(trial: Any, **kwargs: Any) -> TrialOutcome:
        _ = trial
        task: _FakeClearMLTask = clearml_mod.Task.init(project_name="proj/hpo/oom", task_name=kwargs["run_name"])
        try:
            raise errors.pop(0)
        finally:
            task.mark_failed(ignore_errors=False)
            task.close()

    monkeypatch.setattr("mlfw.hpo.runner.run_trial", _failing_run_trial)

    cfg = HpoConfig(
        name="oom-study",
        base_config=base_path,
        output_dir=study_dir,
        objective=ObjectiveConfig(metric="val/loss", direction="minimize"),
        n_trials=5,
        max_consecutive_failures=2,
        search_space={"training.optimizer.lr": FloatRange(type="float", low=0.01, high=0.1)},
    )
    with pytest.raises(FrameworkError, match="consecutive failed trials"):
        run_hpo(cfg, catalog=catalog)

    assert (study_dir / "trials.csv").is_file()
    assert not (study_dir / "trials.csv.tmp").exists()
    with (study_dir / "trials.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2
    assert "OutOfMemoryError" in rows[0]["failure_reason"]
    assert "RuntimeError" in rows[1]["failure_reason"]
    # Two failed trial tasks + one summary task, all cleanly closed (no active-task error).
    assert len(tasks) == 3
    assert all(task.closed for task in tasks)
    assert tasks[-1].init_kwargs["task_name"] == "oom-study-summary"

    # ConfigError must propagate immediately without being swallowed as FAIL.
    def _config_err_trial(trial: Any, **kwargs: Any) -> TrialOutcome:
        _ = (trial, kwargs)
        raise ConfigError("fatal bad config")

    monkeypatch.setattr("mlfw.hpo.runner.run_trial", _config_err_trial)
    cfg_fatal = cfg.model_copy(update={"name": "fatal-study", "output_dir": tmp_path / "study-fatal"})
    with pytest.raises(ConfigError, match="fatal bad config"):
        run_hpo(cfg_fatal, catalog=catalog)


def test_run_hpo_grid_sampler_with_failure_stops_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_path = _write_base_experiment(tmp_path, max_epochs=1)
    study_dir = tmp_path / "study-grid-fail"
    seen: list[str] = []

    def _fake_run_trial(trial: Any, **kwargs: Any) -> TrialOutcome:
        _ = trial
        run_name = str(kwargs["run_name"])
        seen.append(run_name)
        if len(seen) == 2:
            raise RuntimeError("grid point failed")
        return TrialOutcome(
            value=0.25,
            best_epoch=0,
            pruned=False,
            stop_reason=None,
            run_dir=Path(kwargs["output_dir"]),
            clearml_task_id=None,
            best_checkpoint=None,
        )

    monkeypatch.setattr("mlfw.hpo.runner.run_trial", _fake_run_trial)
    cfg = HpoConfig(
        name="grid-fail",
        base_config=base_path,
        output_dir=study_dir,
        objective=ObjectiveConfig(metric="val/loss", direction="minimize"),
        sampler=ComponentConfig(target="GridSampler"),
        pruner=None,
        search_space={"data.loader.batch_size": IntRange(type="int", low=2, high=4, step=2)},
    )
    result = run_hpo(cfg, catalog=_make_catalog())
    assert len(seen) == 2
    assert result.counts == {"complete": 1, "pruned": 0, "failed": 1}


def test_run_hpo_keyboard_interrupt_flushes_artifacts_and_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tasks = _install_fake_clearml(monkeypatch)
    base_path = _write_base_experiment(
        tmp_path,
        max_epochs=1,
        tracking={"clearml": {"_target_": "clearml", "project_name": "proj", "task_name": "base"}},
    )
    study_dir = tmp_path / "study-interrupt"

    clearml_mod: Any = sys.modules["clearml"]

    call_count = 0

    def _interrupting_run_trial(trial: Any, **kwargs: Any) -> TrialOutcome:
        nonlocal call_count
        _ = trial
        call_count += 1
        task: _FakeClearMLTask = clearml_mod.Task.init(project_name="proj/hpo/int", task_name=kwargs["run_name"])
        try:
            if call_count == 2:
                raise KeyboardInterrupt()
            return TrialOutcome(
                value=0.3,
                best_epoch=0,
                pruned=False,
                stop_reason=None,
                run_dir=Path(kwargs["output_dir"]),
                clearml_task_id=task.id,
                best_checkpoint=None,
            )
        finally:
            if call_count == 2:
                task.mark_failed(ignore_errors=False)
            else:
                task.mark_completed(ignore_errors=False)
            task.close()

    monkeypatch.setattr("mlfw.hpo.runner.run_trial", _interrupting_run_trial)

    cfg = HpoConfig(
        name="int-study",
        base_config=base_path,
        output_dir=study_dir,
        objective=ObjectiveConfig(metric="val/loss", direction="minimize"),
        n_trials=5,
        search_space={"training.optimizer.lr": FloatRange(type="float", low=0.01, high=0.1)},
    )
    with pytest.raises(KeyboardInterrupt):
        run_hpo(cfg, catalog=_make_catalog())

    assert (study_dir / "trials.csv").is_file()
    assert (study_dir / "best_config.yaml").is_file()
    with (study_dir / "trials.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert any(row["state"] == "COMPLETE" for row in rows)
    # Trial 0 + Trial 1 (closed before summary) + Summary task.
    assert len(tasks) == 3
    assert all(task.closed for task in tasks)
    assert tasks[-1].init_kwargs["task_name"] == "int-study-summary"


def test_run_hpo_skips_clearml_when_not_configured(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tasks = _install_fake_clearml(monkeypatch)
    base_path = _write_base_experiment(tmp_path, max_epochs=1)
    cfg = HpoConfig(
        name="no-clearml",
        base_config=base_path,
        output_dir=tmp_path / "study-no-clearml",
        objective=ObjectiveConfig(metric="val/loss", direction="minimize"),
        n_trials=2,
        clearml=ClearmlHpoConfig(summary=True),
        sampler=ComponentConfig(target="TPESampler", seed=0),
        pruner=None,
        search_space={"training.optimizer.lr": FloatRange(type="float", low=0.05, high=0.2)},
    )
    result = run_hpo(cfg, catalog=_make_catalog())
    assert result.summary_task_id is None
    assert tasks == []


def test_run_hpo_publishes_clearml_summary_with_importances(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, str]] = []
    tasks = _install_fake_clearml(monkeypatch, offline=False, events=events)
    base_path = _write_base_experiment(
        tmp_path,
        max_epochs=1,
        tracking={
            "clearml": {
                "_target_": "clearml",
                "project_name": "base-proj",
                "task_name": "base-task",
                "output_uri": "s3://bucket/hpo",
            }
        },
    )
    study_dir = tmp_path / "study-summary"
    cfg = HpoConfig(
        name="summary-study",
        base_config=base_path,
        output_dir=study_dir,
        objective=ObjectiveConfig(metric="val/loss", direction="minimize"),
        n_trials=3,
        clearml=ClearmlHpoConfig(summary=True),
        sampler=ComponentConfig(target="TPESampler", seed=1),
        pruner=None,
        search_space={
            "training.optimizer.lr": FloatRange(type="float", low=0.01, high=0.2),
            "data.loader.batch_size": IntRange(type="int", low=2, high=4, step=2),
        },
    )
    result = run_hpo(cfg, catalog=_make_catalog())

    assert result.counts == {"complete": 3, "pruned": 0, "failed": 0}
    assert result.summary_task_id is not None
    # Summary task created via Task.create BEFORE trial 0 + 3 trial tasks, all closed cleanly.
    assert len(tasks) == 4
    assert all(task.closed for task in tasks)

    summary_task = tasks[0]
    trial_tasks = tasks[1:]
    assert summary_task.created_via == "create"
    assert all(task.created_via == "init" for task in trial_tasks)
    assert summary_task.id == result.summary_task_id
    assert summary_task.init_kwargs["project_name"] == "demo/hpo/summary-study"
    assert summary_task.init_kwargs["task_name"] == "summary-study-summary"
    assert summary_task.init_kwargs["task_type"] == "optimizer"
    assert summary_task.added_tags == ["hpo", "study:summary-study", "summary"]
    assert summary_task.output_uri == "s3://bucket/hpo"
    assert summary_task.started is True

    # Summary opened before trial 0 started, updated after every trial, and completed after trial 2.
    create_idx = events.index(("create", summary_task.id))
    first_trial_init_idx = events.index(("init", trial_tasks[0].id))
    assert create_idx < first_trial_init_idx
    summary_flushes = [idx for idx, ev in enumerate(events) if ev == ("flush", summary_task.id)]
    # 3 trial updates + 1 final flush in finish().
    assert len(summary_flushes) == 4
    for idx, trial_task in enumerate(trial_tasks):
        trial_close_idx = events.index(("close", trial_task.id))
        flush_idx = summary_flushes[idx]
        assert trial_close_idx < flush_idx
        if idx + 1 < len(trial_tasks):
            next_trial_init_idx = events.index(("init", trial_tasks[idx + 1].id))
            assert flush_idx < next_trial_init_idx
    assert summary_flushes[-1] > summary_flushes[-2]

    assert summary_task.logger.tables
    assert summary_task.logger.scalars
    assert summary_task.logger.histograms
    assert summary_task.logger.histograms[0]["title"] == "param_importance"
    assert "best_config.yaml" in summary_task.uploaded_artifacts
    assert "trials.csv" in summary_task.uploaded_artifacts
    assert summary_task.completed is True

    # Persisted in study.user_attrs.
    study = optuna.load_study(
        study_name="summary-study",
        storage=f"sqlite:///{(study_dir / 'study.db').resolve()}",
    )
    assert study.user_attrs["clearml_summary_task_id"] == result.summary_task_id


def test_run_hpo_resume_reuses_same_summary_task_and_idempotent_skip_returns_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, str]] = []
    tasks = _install_fake_clearml(monkeypatch, offline=False, events=events)
    base_path = _write_base_experiment(
        tmp_path,
        max_epochs=1,
        tracking={"clearml": {"_target_": "clearml", "project_name": "proj", "task_name": "base"}},
    )
    study_dir = tmp_path / "study-resume-summary"
    trial_calls: list[str] = []

    def _fake_run_trial(trial: Any, **kwargs: Any) -> TrialOutcome:
        _ = trial
        run_name = str(kwargs["run_name"])
        trial_calls.append(run_name)
        return TrialOutcome(
            value=0.5 - 0.05 * len(trial_calls),
            best_epoch=0,
            pruned=False,
            stop_reason=None,
            run_dir=study_dir / "trials" / run_name,
            clearml_task_id=f"task-{len(trial_calls)}",
            best_checkpoint=None,
        )

    monkeypatch.setattr("mlfw.hpo.runner.run_trial", _fake_run_trial)

    base_cfg = HpoConfig(
        name="resume-summary",
        base_config=base_path,
        output_dir=study_dir,
        objective=ObjectiveConfig(metric="val/loss", direction="minimize"),
        n_trials=2,
        clearml=ClearmlHpoConfig(summary=True),
        sampler=ComponentConfig(target="TPESampler", seed=0),
        pruner=None,
        search_space={"training.optimizer.lr": FloatRange(type="float", low=0.01, high=0.1)},
    )
    first = run_hpo(base_cfg, catalog=_make_catalog())
    assert len(trial_calls) == 2
    assert first.summary_task_id is not None
    assert [t.created_via for t in tasks].count("create") == 1
    summary_task = tasks[0]
    assert summary_task.id == first.summary_task_id
    assert summary_task.completed is True

    # Resume to 4 trials -> reuses the exact same summary task ID without calling Task.create again.
    resumed = run_hpo(base_cfg.model_copy(update={"n_trials": 4}), catalog=_make_catalog())
    assert len(trial_calls) == 4
    assert resumed.summary_task_id == first.summary_task_id
    assert [t.created_via for t in tasks].count("create") == 1
    assert len(summary_task.started_calls) == 2
    assert summary_task.finish_count == 2

    # Idempotent re-run with n_trials=4 -> skips Task.create, mark_started, and finish; still returns saved ID.
    events.clear()
    first.trials_csv.unlink()
    assert first.best_config_path is not None
    first.best_config_path.unlink()

    noop = run_hpo(base_cfg.model_copy(update={"n_trials": 4}), catalog=_make_catalog())
    assert len(trial_calls) == 4
    assert noop.summary_task_id == first.summary_task_id
    assert events == []
    assert [t.created_via for t in tasks].count("create") == 1
    assert len(summary_task.started_calls) == 2
    assert summary_task.finish_count == 2
    assert noop.trials_csv.is_file()
    assert noop.best_config_path is not None and noop.best_config_path.is_file()


def test_run_hpo_transient_summary_update_failure_warns_and_continues(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    tasks = _install_fake_clearml(monkeypatch, offline=False)
    base_path = _write_base_experiment(
        tmp_path,
        max_epochs=1,
        tracking={"clearml": {"_target_": "clearml", "project_name": "proj", "task_name": "base"}},
    )
    study_dir = tmp_path / "study-transient-update"
    trial_calls: list[str] = []

    def _fake_run_trial(trial: Any, **kwargs: Any) -> TrialOutcome:
        _ = trial
        run_name = str(kwargs["run_name"])
        trial_calls.append(run_name)
        return TrialOutcome(
            value=0.3 - 0.1 * len(trial_calls),
            best_epoch=0,
            pruned=False,
            stop_reason=None,
            run_dir=study_dir / "trials" / run_name,
            clearml_task_id=f"task-{len(trial_calls)}",
            best_checkpoint=None,
        )

    from mlfw.tracking import ClearMLHpoSummary

    original_update = ClearMLHpoSummary.update
    update_calls = 0

    def _flaky_update(self: ClearMLHpoSummary, snapshot: Any) -> None:
        nonlocal update_calls
        update_calls += 1
        if update_calls == 1:
            raise RuntimeError("transient network blip")
        original_update(self, snapshot)

    monkeypatch.setattr("mlfw.hpo.runner.run_trial", _fake_run_trial)
    monkeypatch.setattr(ClearMLHpoSummary, "update", _flaky_update)

    cfg = HpoConfig(
        name="transient-study",
        base_config=base_path,
        output_dir=study_dir,
        objective=ObjectiveConfig(metric="val/loss", direction="minimize"),
        n_trials=2,
        clearml=ClearmlHpoConfig(summary=True),
        sampler=ComponentConfig(target="TPESampler", seed=0),
        pruner=None,
        search_space={"training.optimizer.lr": FloatRange(type="float", low=0.01, high=0.1)},
    )
    with caplog.at_level(logging.WARNING):
        result = run_hpo(cfg, catalog=_make_catalog())

    assert trial_calls == ["trial-000", "trial-001"]
    assert update_calls == 2
    assert result.counts == {"complete": 2, "pruned": 0, "failed": 0}
    assert result.trials_csv.is_file()
    assert result.best_config_path is not None and result.best_config_path.is_file()
    assert tasks[0].completed is True
    assert tasks[0].closed is True
    assert any("transient network blip" in rec.message for rec in caplog.records)


def test_run_hpo_final_update_failure_still_finishes_summary_and_keeps_local_results(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    tasks = _install_fake_clearml(monkeypatch, offline=False)
    base_path = _write_base_experiment(
        tmp_path,
        max_epochs=1,
        tracking={"clearml": {"_target_": "clearml", "project_name": "proj", "task_name": "base"}},
    )
    study_dir = tmp_path / "study-final-update-fail"

    def _fake_run_trial(trial: Any, **kwargs: Any) -> TrialOutcome:
        _ = trial
        run_name = str(kwargs["run_name"])
        return TrialOutcome(
            value=0.25,
            best_epoch=0,
            pruned=False,
            stop_reason=None,
            run_dir=study_dir / "trials" / run_name,
            clearml_task_id="task-0",
            best_checkpoint=None,
        )

    from mlfw.tracking import ClearMLHpoSummary

    def _always_failing_update(self: ClearMLHpoSummary, snapshot: Any) -> None:
        _ = (self, snapshot)
        raise RuntimeError("summary server down")

    monkeypatch.setattr("mlfw.hpo.runner.run_trial", _fake_run_trial)
    monkeypatch.setattr(ClearMLHpoSummary, "update", _always_failing_update)

    cfg = HpoConfig(
        name="final-fail-study",
        base_config=base_path,
        output_dir=study_dir,
        objective=ObjectiveConfig(metric="val/loss", direction="minimize"),
        n_trials=1,
        clearml=ClearmlHpoConfig(summary=True),
        sampler=ComponentConfig(target="TPESampler", seed=0),
        pruner=None,
        search_space={"training.optimizer.lr": FloatRange(type="float", low=0.01, high=0.1)},
    )
    with caplog.at_level(logging.WARNING):
        result = run_hpo(cfg, catalog=_make_catalog())

    assert result.counts == {"complete": 1, "pruned": 0, "failed": 0}
    assert result.summary_task_id == tasks[0].id
    assert result.trials_csv.is_file()
    assert result.best_config_path is not None and result.best_config_path.is_file()
    assert tasks[0].completed is True
    assert tasks[0].closed is True
    assert tasks[0].finish_count == 1
    assert any("summary server down" in rec.message for rec in caplog.records)


@pytest.mark.parametrize("mode", ["interrupt", "limit_error"])
def test_run_hpo_summary_failure_does_not_mask_primary_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    mode: str,
) -> None:
    base_path = _write_base_experiment(
        tmp_path,
        max_epochs=1,
        tracking={"clearml": {"_target_": "clearml", "project_name": "proj", "task_name": "base"}},
    )
    study_dir = tmp_path / f"study-mask-{mode}"
    finish_calls: list[tuple[bool, str | None]] = []

    def _failing_trial(trial: Any, **kwargs: Any) -> TrialOutcome:
        _ = (trial, kwargs)
        if mode == "interrupt":
            raise KeyboardInterrupt()
        raise RuntimeError("trial boom")

    from mlfw.tracking import ClearMLHpoSummary

    def _fake_open(self: ClearMLHpoSummary, *, existing_task_id: str | None = None) -> str | None:
        _ = existing_task_id
        self._task_id = "sum-mask-id"
        return "sum-mask-id"

    def _fake_update(self: ClearMLHpoSummary, snapshot: Any) -> None:
        _ = (self, snapshot)

    def _failing_finish(
        self: ClearMLHpoSummary,
        *,
        failed: bool = False,
        aborted_reason: str | None = None,
    ) -> str | None:
        _ = self
        finish_calls.append((failed, aborted_reason))
        raise RuntimeError("clearml summary offline")

    monkeypatch.setattr("mlfw.hpo.runner.run_trial", _failing_trial)
    monkeypatch.setattr(ClearMLHpoSummary, "open", _fake_open)
    monkeypatch.setattr(ClearMLHpoSummary, "update", _fake_update)
    monkeypatch.setattr(ClearMLHpoSummary, "finish", _failing_finish)

    cfg = HpoConfig(
        name=f"mask-{mode}",
        base_config=base_path,
        output_dir=study_dir,
        objective=ObjectiveConfig(metric="val/loss", direction="minimize"),
        n_trials=3,
        max_consecutive_failures=1,
        clearml=ClearmlHpoConfig(summary=True),
        search_space={"training.optimizer.lr": FloatRange(type="float", low=0.01, high=0.1)},
    )
    expected_exc: type[BaseException] = KeyboardInterrupt if mode == "interrupt" else FrameworkError
    with caplog.at_level(logging.WARNING), pytest.raises(expected_exc):
        run_hpo(cfg, catalog=_make_catalog())

    assert (study_dir / "trials.csv").is_file()
    if mode == "interrupt":
        assert finish_calls == [(False, "interrupted_by_user")]
    else:
        assert finish_calls == [(True, None)]
    assert any("clearml summary offline" in rec.message for rec in caplog.records)


@pytest.mark.parametrize("mode", ["interrupt", "limit_error", "sync_only"])
def test_run_hpo_sync_failure_still_finishes_summary_without_masking_primary_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    mode: str,
) -> None:
    from mlfw.hpo import runner as runner_mod
    from mlfw.tracking import ClearMLHpoSummary

    base_path = _write_base_experiment(
        tmp_path,
        max_epochs=1,
        tracking={"clearml": {"_target_": "clearml", "project_name": "proj", "task_name": "base"}},
    )
    study_dir = tmp_path / f"study-sync-fail-{mode}"
    finish_calls: list[tuple[bool, str | None]] = []
    sync_calls = 0
    sync_failed = False
    updates_after_sync_failure = 0
    original_sync = runner_mod._sync_study_artifacts

    def _trial_fn(trial: Any, **kwargs: Any) -> TrialOutcome:
        _ = trial
        if mode == "interrupt":
            raise KeyboardInterrupt()
        if mode == "limit_error":
            raise RuntimeError("trial boom")
        return TrialOutcome(
            value=0.25,
            best_epoch=0,
            pruned=False,
            stop_reason=None,
            run_dir=study_dir / "trials" / str(kwargs["run_name"]),
            clearml_task_id="task-0",
            best_checkpoint=None,
        )

    def _failing_sync(*args: Any, **kwargs: Any) -> Any:
        nonlocal sync_calls, sync_failed
        sync_calls += 1
        # interrupt skips _on_trial_end, so call 1 is in finally; other modes hit _on_trial_end first.
        if sync_calls == (1 if mode == "interrupt" else 2):
            sync_failed = True
            raise RuntimeError("sync boom")
        return original_sync(*args, **kwargs)

    def _fake_open(self: ClearMLHpoSummary, *, existing_task_id: str | None = None) -> str | None:
        _ = existing_task_id
        self._task_id = "sum-sync-fail-id"
        return "sum-sync-fail-id"

    def _fake_update(self: ClearMLHpoSummary, snapshot: Any) -> None:
        nonlocal updates_after_sync_failure
        _ = (self, snapshot)
        updates_after_sync_failure += int(sync_failed)

    def _recording_finish(
        self: ClearMLHpoSummary,
        *,
        failed: bool = False,
        aborted_reason: str | None = None,
    ) -> str | None:
        _ = self
        finish_calls.append((failed, aborted_reason))
        return "sum-sync-fail-id"

    monkeypatch.setattr("mlfw.hpo.runner.run_trial", _trial_fn)
    monkeypatch.setattr("mlfw.hpo.runner._sync_study_artifacts", _failing_sync)
    monkeypatch.setattr(ClearMLHpoSummary, "open", _fake_open)
    monkeypatch.setattr(ClearMLHpoSummary, "update", _fake_update)
    monkeypatch.setattr(ClearMLHpoSummary, "finish", _recording_finish)

    cfg = HpoConfig(
        name=f"sync-fail-{mode}",
        base_config=base_path,
        output_dir=study_dir,
        objective=ObjectiveConfig(metric="val/loss", direction="minimize"),
        n_trials=1 if mode == "sync_only" else 3,
        max_consecutive_failures=1,
        clearml=ClearmlHpoConfig(summary=True),
        search_space={"training.optimizer.lr": FloatRange(type="float", low=0.01, high=0.1)},
    )
    expected_exc: dict[str, type[BaseException]] = {
        "interrupt": KeyboardInterrupt,
        "limit_error": FrameworkError,
        "sync_only": RuntimeError,
    }
    with caplog.at_level(logging.WARNING), pytest.raises(expected_exc[mode]):
        run_hpo(cfg, catalog=_make_catalog())

    assert sync_failed is True
    assert updates_after_sync_failure == 0
    assert finish_calls == ([(False, "interrupted_by_user")] if mode == "interrupt" else [(True, None)])
    assert any("sync boom" in rec.message for rec in caplog.records)


def test_patient_pruner_yaml_round_trip_and_python_component_config(tmp_path: Path) -> None:
    base_path = _write_base_experiment(tmp_path)
    yaml_path = tmp_path / "patient.yaml"
    yaml_path.write_text(
        yaml.safe_dump(
            {
                "name": "patient-study",
                "base_config": str(base_path),
                "objective": {"metric": "val/label/acc", "direction": "maximize"},
                "pruner": {
                    "_target_": "PatientPruner",
                    "patience": 2,
                    "min_delta": 0.005,
                    "wrapped_pruner": {
                        "_target_": "MedianPruner",
                        "n_startup_trials": 4,
                        "n_warmup_steps": 3,
                    },
                },
                "search_space": {
                    "training.optimizer.lr": {"type": "float", "low": 0.01, "high": 0.1},
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    loaded = load_hpo_config(yaml_path)
    pruner = resolve_optuna_pruner(loaded.pruner)
    assert isinstance(pruner, optuna.pruners.PatientPruner)
    assert pruner._patience == 2
    assert pruner._min_delta == 0.005
    assert isinstance(pruner._wrapped_pruner, optuna.pruners.MedianPruner)
    assert pruner._wrapped_pruner._n_startup_trials == 4
    assert pruner._wrapped_pruner._n_warmup_steps == 3

    round_trip_path = tmp_path / "round_trip.yaml"
    round_trip_path.write_text(format_hpo_yaml(loaded), encoding="utf-8")
    reloaded = load_hpo_config(round_trip_path)
    reloaded_pruner = resolve_optuna_pruner(reloaded.pruner)
    assert isinstance(reloaded_pruner, optuna.pruners.PatientPruner)
    assert isinstance(reloaded_pruner._wrapped_pruner, optuna.pruners.MedianPruner)
    assert reloaded_pruner._wrapped_pruner._n_startup_trials == 4

    python_cfg = ComponentConfig(
        target="PatientPruner",
        patience=3,
        wrapped_pruner=ComponentConfig(target="MedianPruner", n_startup_trials=2),
    )
    python_pruner = resolve_optuna_pruner(python_cfg)
    assert isinstance(python_pruner, optuna.pruners.PatientPruner)
    assert python_pruner._patience == 3
    assert isinstance(python_pruner._wrapped_pruner, optuna.pruners.MedianPruner)
    assert python_pruner._wrapped_pruner._n_startup_trials == 2


def test_patient_pruner_with_null_wrapped_pruner(tmp_path: Path) -> None:
    base_path = _write_base_experiment(tmp_path)
    yaml_path = tmp_path / "patient_null.yaml"
    yaml_path.write_text(
        yaml.safe_dump(
            {
                "name": "patient-null",
                "base_config": str(base_path),
                "objective": {"metric": "val/label/acc", "direction": "maximize"},
                "pruner": {
                    "_target_": "PatientPruner",
                    "patience": 2,
                    "wrapped_pruner": None,
                },
                "search_space": {
                    "training.optimizer.lr": {"type": "float", "low": 0.01, "high": 0.1},
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    loaded = load_hpo_config(yaml_path)
    pruner = resolve_optuna_pruner(loaded.pruner)
    assert isinstance(pruner, optuna.pruners.PatientPruner)
    assert pruner._wrapped_pruner is None


@pytest.mark.parametrize(
    ("pruner_cfg", "match"),
    [
        (
            ComponentConfig(target="PatientPruner", patience=2, wrapped_pruner={"n_startup_trials": 5}),
            "wrapped_pruner",
        ),
        (
            ComponentConfig(
                target="PatientPruner",
                patience=-1,
                wrapped_pruner={"_target_": "MedianPruner"},
            ),
            "patience",
        ),
        (
            ComponentConfig(
                target="PatientPruner",
                patience=2,
                wrapped_pruner={"_target_": "NoSuchPruner"},
            ),
            "NoSuchPruner",
        ),
        (
            ComponentConfig(
                target="PatientPruner",
                patience=2,
                wrapped_pruner={"_target_": "MedianPruner", "bad_kw": 1},
            ),
            "bad_kw",
        ),
    ],
)
def test_patient_pruner_invalid_configs_fail_fast(
    tmp_path: Path,
    pruner_cfg: ComponentConfig,
    match: str,
) -> None:
    base_path = _write_base_experiment(tmp_path)
    cfg = HpoConfig(
        name="bad-patient",
        base_config=base_path,
        objective=ObjectiveConfig(metric="val/label/acc", direction="maximize"),
        pruner=pruner_cfg,
        search_space={"training.optimizer.lr": FloatRange(type="float", low=0.01, high=0.1)},
    )
    with pytest.raises(ConfigError, match=match):
        validate_hpo(cfg, catalog=_make_catalog())


def test_resolve_optuna_sampler_instantiates_nested_sampler() -> None:
    sampler_cfg = ComponentConfig(
        target="CmaEsSampler",
        seed=3,
        independent_sampler={"_target_": "RandomSampler", "seed": 7},
    )
    sampler, grid_size = resolve_optuna_sampler(
        sampler_cfg,
        {"training.optimizer.lr": FloatRange(type="float", low=0.01, high=0.1)},
    )
    assert grid_size is None
    assert isinstance(sampler, optuna.samplers.CmaEsSampler)
    assert isinstance(sampler._independent_sampler, optuna.samplers.RandomSampler)
    assert sampler._independent_sampler._rng.rng.get_state()[1][0] == 7


def test_run_hpo_clearml_summary_formats_patient_pruner_name(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mlfw.tracking import ClearMLHpoSummary

    base_path = _write_base_experiment(
        tmp_path,
        max_epochs=1,
        tracking={"clearml": {"_target_": "clearml", "project_name": "proj", "task_name": "base"}},
    )
    study_dir = tmp_path / "study-patient-summary"
    captured_meta: list[dict[str, Any]] = []
    original_init = ClearMLHpoSummary.__init__

    def _recording_init(self: ClearMLHpoSummary, *args: Any, **kwargs: Any) -> None:
        captured_meta.append(dict(kwargs.get("hpo_meta") or {}))
        original_init(self, *args, **kwargs)

    def _fake_trial(trial: Any, **kwargs: Any) -> TrialOutcome:
        _ = trial
        return TrialOutcome(
            value=0.5,
            best_epoch=0,
            pruned=False,
            stop_reason=None,
            run_dir=study_dir / "trials" / str(kwargs["run_name"]),
            clearml_task_id="task-0",
            best_checkpoint=None,
        )

    monkeypatch.setattr(ClearMLHpoSummary, "__init__", _recording_init)
    monkeypatch.setattr(ClearMLHpoSummary, "open", lambda self, *, existing_task_id=None: "sum-id")
    monkeypatch.setattr(ClearMLHpoSummary, "update", lambda self, snapshot: None)
    monkeypatch.setattr(ClearMLHpoSummary, "finish", lambda self, *, failed=False, aborted_reason=None: "sum-id")
    monkeypatch.setattr("mlfw.hpo.runner.run_trial", _fake_trial)

    cfg = HpoConfig(
        name="patient-summary",
        base_config=base_path,
        output_dir=study_dir,
        objective=ObjectiveConfig(metric="val/label/acc", direction="maximize"),
        n_trials=1,
        pruner=ComponentConfig(
            target="PatientPruner",
            patience=2,
            wrapped_pruner={"_target_": "MedianPruner", "n_startup_trials": 3},
        ),
        clearml=ClearmlHpoConfig(summary=True),
        search_space={"training.optimizer.lr": FloatRange(type="float", low=0.01, high=0.1)},
    )
    run_hpo(cfg, catalog=_make_catalog())

    assert len(captured_meta) == 1
    assert captured_meta[0]["pruner"] == "PatientPruner(MedianPruner)"
