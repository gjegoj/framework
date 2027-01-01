"""Tests for experiment run orchestration."""

import logging
import math
from pathlib import Path

import pytest
import torch

from mlfw.config import (
    ComponentConfig,
    ExperimentConfig,
    HeadConfig,
    MetricConfig,
    SchedulerConfig,
    format_config_yaml,
    load_config,
)
from mlfw.core import Category, ComponentCatalog, ConfigError, DataError
from mlfw.models import LinearHead
from mlfw.pipeline import evaluate_checkpoint, load_builtin_packages, run_experiment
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


def test_run_without_test_split_or_checkpoint_does_not_require_best_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    monkeypatch.setattr(sys, "argv", ["/venv/bin/mlfw", "train", "cfg.yaml"])
    config = make_config(tmp_path)
    result = run_experiment(config)

    assert result.best_checkpoint is None
    assert result.run_dir == tmp_path / "run"
    assert result.metrics
    assert all(math.isfinite(value) for value in result.metrics.values())
    assert not any(name.startswith("test/") for name in result.metrics)

    saved_config = result.run_dir / "config.yaml"
    assert saved_config.is_file()
    reloaded = load_config(saved_config)
    assert reloaded.run.project == "default"
    assert reloaded.run.name == config.run.name

    run_log = (result.run_dir / "run.log").read_text(encoding="utf-8")
    assert "Command: mlfw train cfg.yaml" in run_log
    assert "Resolved config:" in run_log
    assert "project: default" in run_log
    assert "Final metrics:" not in run_log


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


def test_run_experiment_logs_failure_before_closing_tracker_and_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import patch

    from unit.pipeline.test_tracking import RecordingTracker

    events: list[str] = []
    tracker = RecordingTracker()
    original_finish = tracker.finish

    def record_finish(*, failed: bool) -> None:
        events.append(f"finish:{failed}")
        original_finish(failed=failed)

    monkeypatch.setattr(tracker, "finish", record_finish)

    catalog = load_builtin_packages(ComponentCatalog())
    catalog.registry(Category.TRACKING).register("record")(lambda: tracker)
    config = make_config(tmp_path)
    config.tracking["team"] = ComponentConfig(target="record")

    original_log = logging.Logger.log

    def capture_log(self: logging.Logger, level: int, msg: object, *args: object, **kwargs: object) -> None:
        if level >= logging.ERROR:
            events.append("log_error")
        original_log(self, level, msg, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(logging.Logger, "log", capture_log)

    with (
        patch("lightning.Trainer.fit", side_effect=RuntimeError("boom during fit")),
        pytest.raises(RuntimeError, match="boom during fit"),
    ):
        run_experiment(config, catalog=catalog)

    assert "log_error" in events
    assert "finish:True" in events
    assert events.index("log_error") < events.index("finish:True")
    run_log = (config.run.output_dir / "run.log").read_text(encoding="utf-8")
    assert "RuntimeError: boom during fit" in run_log
    assert "Traceback (most recent call last)" in run_log


def test_run_experiment_logs_keyboard_interrupt_and_marks_tracker_failed(tmp_path: Path) -> None:
    from unittest.mock import patch

    from unit.pipeline.test_tracking import RecordingTracker

    tracker = RecordingTracker()
    catalog = load_builtin_packages(ComponentCatalog())
    catalog.registry(Category.TRACKING).register("record")(lambda: tracker)
    config = make_config(tmp_path)
    config.tracking["team"] = ComponentConfig(target="record")

    with (
        patch("lightning.Trainer.fit", side_effect=KeyboardInterrupt()),
        pytest.raises(KeyboardInterrupt),
    ):
        run_experiment(config, catalog=catalog)

    assert tracker.finishes == [True]
    run_log = (config.run.output_dir / "run.log").read_text(encoding="utf-8")
    assert "Run interrupted by user." in run_log
    assert "Traceback" not in run_log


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
    config.training.optimizer = ComponentConfig(target="SGD", lr=-0.1)
    with pytest.raises(ConfigError, match=r"already exists.*run\.output_dir.*run\.resume"):
        run_experiment(config)
    assert saved_config.read_bytes() == original
    assert run_log.read_bytes() == original_log
    assert result.best_checkpoint.read_bytes() == checkpoint

    config.training.optimizer = ComponentConfig(target="SGD", lr=0.1)
    config.run.resume = result.best_checkpoint
    config.data.source = ComponentConfig(target="table", path=tmp_path / "missing.csv")
    with pytest.raises(DataError, match="does not exist"):
        run_experiment(config)
    assert saved_config.read_bytes() == original
    assert result.best_checkpoint.read_bytes() == checkpoint


def test_warm_start_cannot_reuse_an_existing_run_directory(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    config.callbacks["checkpoint"] = ComponentConfig(target="ModelCheckpoint", filename="best")
    previous = run_experiment(config)
    assert previous.best_checkpoint is not None

    config.run.name = "fine-tune"
    config.run.checkpoint = previous.best_checkpoint
    with pytest.raises(ConfigError, match=r"fine-tune.*already exists.*run\.output_dir"):
        run_experiment(config)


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


def test_run_experiment_rejects_missing_checkpoint_and_resume_before_creating_output_dir(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    config.run.checkpoint = tmp_path / "missing.ckpt"
    with pytest.raises(ConfigError, match="Checkpoint file not found"):
        run_experiment(config)
    assert not config.run.output_dir.exists()

    config.run.checkpoint = None
    config.run.resume = tmp_path / "missing_last.ckpt"
    with pytest.raises(ConfigError, match="Resume checkpoint not found"):
        run_experiment(config)
    assert not config.run.output_dir.exists()


def test_run_experiment_skips_test_split_when_run_test_is_false(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    config.data.split = config.data.split.model_copy(update={"test_size": 0.25})
    config.run.test = False

    result = run_experiment(config)
    assert not any(name.startswith("test/") for name in result.metrics)


@pytest.mark.parametrize("output_dir", ["run", "resumed"])
def test_run_experiment_resumes_from_full_checkpoint(tmp_path: Path, output_dir: str) -> None:
    import lightning

    catalog = load_builtin_packages(ComponentCatalog())
    seen_epochs: list[int] = []
    momentum_states: list[bool] = []

    class _Recorder(lightning.Callback):
        def on_train_epoch_start(self, trainer: lightning.Trainer, pl_module: lightning.LightningModule) -> None:
            del pl_module
            seen_epochs.append(trainer.current_epoch)
            optimizer = trainer.optimizers[0]
            momentum_states.append(any("momentum_buffer" in state for state in optimizer.state.values()))

    catalog.registry(Category.CALLBACKS).register("recorder")(_Recorder)

    config = make_config(tmp_path)
    config.training.optimizer = ComponentConfig(target="SGD", lr=0.05, momentum=0.9)
    config.training.max_epochs = 1
    config.callbacks["checkpoint"] = ComponentConfig(
        target="ModelCheckpoint",
        dirpath=tmp_path / "ckpts",
        filename="last",
    )
    config.callbacks["recorder"] = ComponentConfig(target="recorder")
    first = run_experiment(config, catalog=catalog)
    assert first.best_checkpoint is not None
    assert seen_epochs == [0]
    assert momentum_states == [False]

    first_ckpt = torch.load(first.best_checkpoint, map_location="cpu", weights_only=False)
    first_step = first_ckpt["global_step"]
    assert first_step > 0

    seen_epochs.clear()
    momentum_states.clear()
    resumed_cfg = make_config(tmp_path)
    resumed_cfg.run.output_dir = tmp_path / output_dir
    resumed_cfg.run.resume = first.best_checkpoint
    resumed_cfg.training.optimizer = ComponentConfig(target="SGD", lr=0.05, momentum=0.9)
    resumed_cfg.training.max_epochs = 2
    resumed_cfg.callbacks["checkpoint"] = ComponentConfig(
        target="ModelCheckpoint",
        dirpath=tmp_path / "resumed_ckpts",
        filename="final",
    )
    resumed_cfg.callbacks["recorder"] = ComponentConfig(target="recorder")
    resumed = run_experiment(resumed_cfg, catalog=catalog)
    assert load_config(resumed.run_dir / "config.yaml").training.max_epochs == 2
    assert math.isfinite(resumed.metrics["train/loss"])
    assert seen_epochs == [1]
    assert momentum_states == [True]
    assert resumed.best_checkpoint is not None
    resumed_ckpt = torch.load(resumed.best_checkpoint, map_location="cpu", weights_only=False)
    assert resumed_ckpt["global_step"] > first_step


def test_carryover_column_none_task_validation_rules(tmp_path: Path) -> None:
    from mlfw.pipeline.build import build_experiment, validate_experiment

    ckpt = tmp_path / "dummy.ckpt"
    ckpt.write_bytes(b"")

    conflict_cfg = make_config(tmp_path)
    conflict_cfg.run.checkpoint = ckpt
    conflict_cfg.model = conflict_cfg.model.model_validate(
        {**conflict_cfg.model.model_dump(by_alias=True), "checkpoint_path": str(ckpt)}
    )
    with pytest.raises(ConfigError, match=r"run\.checkpoint/run\.resume or model\.checkpoint_path"):
        validate_experiment(conflict_cfg)

    def _carryover_cfg() -> ExperimentConfig:
        cfg: ExperimentConfig = make_config(tmp_path)
        cfg.tasks["old"] = cfg.tasks["label"].model_copy(
            update={
                "weight": 0.0,
                "target_encoder": ComponentConfig(target="label", column=None, classes=["c0", "c1"]),
                "loss": None,
                "metrics": {},
                "lr": None,
            }
        )
        return cfg

    # Combined violations are reported together in a single ConfigError.
    bad_all = _carryover_cfg()
    bad_all.tasks["old"].weight = 1.0
    bad_all.tasks["old"].loss = ComponentConfig(target="cross_entropy")
    bad_all.tasks["old"].metrics = {"acc": MetricConfig(target="MulticlassAccuracy")}
    bad_all.tasks["old"].lr = 0.01
    with pytest.raises(ConfigError, match=r"tasks\.old.*set weight=0\.0; remove loss, metrics, lr"):
        build_experiment(bad_all)

    # Anneal on carryover task rejected.
    bad_anneal = _carryover_cfg()
    bad_anneal.callbacks["anneal"] = ComponentConfig(
        target="anneal",
        task="old",
        parameter="weight",
        start=0.0,
        end=1.0,
    )
    with pytest.raises(ConfigError, match=r"Anneal: task 'old' has no loss"):
        build_experiment(bad_anneal)

    # Temporary Freeze on carryover head rejected; omitting Freeze auto-freezes permanently.
    bad_freeze = _carryover_cfg()
    bad_freeze.callbacks["freeze"] = ComponentConfig(target="freeze", modules=["heads.old"], until=1)
    with pytest.raises(ConfigError, match=r"cannot temporarily freeze or train BatchNorm on carry-over head"):
        build_experiment(bad_freeze)

    auto_frozen = build_experiment(_carryover_cfg())
    from mlfw.callbacks import Freeze

    freeze_cbs = [cb for cb in auto_frozen.callbacks if isinstance(cb, Freeze)]
    assert len(freeze_cbs) == 1
    assert freeze_cbs[0].modules == ("heads.old",)
    assert freeze_cbs[0].until is None
    assert freeze_cbs[0].train_bn is False

    # Invalid run.allow_missing submodule path rejected.
    saved = tmp_path / "base.ckpt"
    built_base = build_experiment(make_config(tmp_path))
    torch.save({"state_dict": {f"model.{k}": v for k, v in built_base.model.state_dict().items()}}, saved)
    bad_allow = make_config(tmp_path)
    bad_allow.run.checkpoint = saved
    bad_allow.run.allow_missing = ("heads.nonexistent",)
    with pytest.raises(ConfigError, match=r"run\.allow_missing: unknown module path 'heads\.nonexistent'"):
        build_experiment(bad_allow)


def test_full_model_warm_start_and_initial_weight_override_rules(tmp_path: Path) -> None:
    from mlfw.pipeline.build import build_experiment

    catalog = load_builtin_packages(ComponentCatalog())
    pretrained_calls: list[bool] = []

    from collections.abc import Mapping
    from typing import Any, ClassVar

    from mlfw.core import InputInfo, Layout, TensorInfo
    from mlfw.models import Model

    class _PretrainedStub(Model):
        initial_weight_overrides: ClassVar[dict[str, Any]] = {"pretrained": False}

        def __init__(self, pretrained: bool = True) -> None:
            super().__init__()
            pretrained_calls.append(pretrained)
            self.encoder = torch.nn.Sequential(torch.nn.Linear(1, 2))

        @property
        def feature_info(self) -> dict[str, TensorInfo | None]:
            return {"pooled": TensorInfo(Layout.GLOBAL, 2)}

        def extract_features(self, inputs: Mapping[str, Any]) -> dict[str, torch.Tensor]:
            return {"pooled": self.encoder(inputs["feature"])}

        def resolve_inputs(
            self,
            available_inputs: Mapping[str, InputInfo],
            inputs: object = None,
        ) -> None:
            del available_inputs, inputs

    catalog.registry(Category.MODELS).register("pretrained_stub")(_PretrainedStub)

    # Baseline: no checkpoint -> pretrained=True.
    base_cfg = make_config(tmp_path)
    base_cfg.model = base_cfg.model.model_validate({"_target_": "pretrained_stub", "pretrained": True})
    built_base = build_experiment(base_cfg, catalog=catalog)
    assert pretrained_calls[-1] is True

    ckpt = tmp_path / "full.ckpt"
    torch.save({"state_dict": {f"model.{k}": v.clone() for k, v in built_base.model.state_dict().items()}}, ckpt)

    # Full-model warm-start: pretrained suppressed and weights restored strictly.
    warm_cfg = make_config(tmp_path)
    warm_cfg.model = warm_cfg.model.model_validate({"_target_": "pretrained_stub", "pretrained": True})
    warm_cfg.run.checkpoint = ckpt
    built_warm = build_experiment(warm_cfg, catalog=catalog)
    assert pretrained_calls[-1] is False
    torch.testing.assert_close(
        built_warm.model.state_dict()["encoder.0.weight"],
        built_base.model.state_dict()["encoder.0.weight"],
    )

    # Partial encoder allow_missing keeps initial pretrained weights enabled.
    partial_cfg = make_config(tmp_path)
    partial_cfg.model = partial_cfg.model.model_validate({"_target_": "pretrained_stub", "pretrained": True})
    partial_cfg.run.checkpoint = ckpt
    partial_cfg.run.allow_missing = ("encoder.0",)
    build_experiment(partial_cfg, catalog=catalog)
    assert pretrained_calls[-1] is True

    # Resume suppresses initial pretrained weights.
    resume_cfg = make_config(tmp_path)
    resume_cfg.model = resume_cfg.model.model_validate({"_target_": "pretrained_stub", "pretrained": True})
    resume_cfg.run.resume = ckpt
    build_experiment(resume_cfg, catalog=catalog)
    assert pretrained_calls[-1] is False


def test_run_test_false_allows_native_weight_averaging_with_test_split(tmp_path: Path) -> None:
    from mlfw.pipeline.build import build_experiment

    config = make_config(tmp_path)
    config.data.split = config.data.split.model_copy(update={"test_size": 0.25})
    config.callbacks["avg"] = ComponentConfig(target="WeightAveraging")
    config.callbacks["checkpoint"] = ComponentConfig(target="ModelCheckpoint", save_weights_only=False)
    config.run.test = True
    with pytest.raises(ConfigError, match="WeightAveraging"):
        build_experiment(config)

    config.run.test = False
    assert build_experiment(config) is not None


def test_carryover_mask_head_allows_mixup_batch_transform(tmp_path: Path) -> None:
    from mlfw.pipeline.build import build_experiment

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    import numpy as np
    import pandas as pd
    from PIL import Image

    rows = []
    for index in range(4):
        path = img_dir / f"{index}.png"
        Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(path)
        rows.append({"image": str(path), "label": "cat" if index % 2 == 0 else "dog"})
    csv_path = tmp_path / "mix.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    config = ExperimentConfig.model_validate(
        {
            "run": {"name": "mixup-carryover", "output_dir": str(tmp_path / "out")},
            "data": {
                "source": {"_target_": "table", "path": str(csv_path)},
                "split": {"_target_": "random", "val_size": 0.25, "seed": 0},
                "inputs": {"image": {"_target_": "image", "column": "image"}},
                "loader": {"batch_size": 2, "num_workers": 0},
            },
            "transforms": {
                "train": {"_target_": "albumentations", "steps": [{"_target_": "ToTensorV2"}]},
                "val": {"_target_": "albumentations", "steps": [{"_target_": "ToTensorV2"}]},
                "batch": {"_target_": "MixUp", "alpha": 0.4},
            },
            "model": {"_target_": "timm", "model_name": "resnet18", "pretrained": False},
            "tasks": {
                "old_seg": {
                    "_target_": "segmentation",
                    "weight": 0.0,
                    "target_encoder": {"_target_": "mask", "column": None, "classes": ["bg", "fg"]},
                    "head": {"_target_": "conv", "source": "unpooled"},
                },
                "new_cls": {
                    "_target_": "classification",
                    "target_encoder": {"_target_": "label", "column": "label", "classes": ["cat", "dog"]},
                },
            },
            "training": {"optimizer": {"_target_": "SGD", "lr": 0.01}, "max_epochs": 1},
        }
    )
    built = build_experiment(config)
    assert set(built.tasks) == {"old_seg", "new_cls"}
    assert set(built.training_module.tasks) == {"new_cls"}


def test_evaluate_checkpoint_matches_run_experiment_and_supports_raw_state_dict(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    config.data.split = config.data.split.model_copy(update={"test_size": 0.25})
    config.callbacks["checkpoint"] = ComponentConfig(
        target="ModelCheckpoint", monitor="val/loss", mode="min", dirpath=tmp_path / "checkpoints"
    )
    result = run_experiment(config)
    assert result.best_checkpoint is not None
    expected = {key: value for key, value in result.metrics.items() if key.startswith("test/")}
    assert expected

    actual = evaluate_checkpoint(config, checkpoint=result.best_checkpoint).metrics
    assert set(actual) == set(expected)
    for key, value in expected.items():
        assert actual[key] == pytest.approx(value, abs=1e-6)

    raw_ckpt = tmp_path / "raw_model.pt"
    payload = torch.load(result.best_checkpoint, map_location="cpu", weights_only=True)
    raw_model_state = {
        key.removeprefix("model."): tensor for key, tensor in payload["state_dict"].items() if key.startswith("model.")
    }
    torch.save(raw_model_state, raw_ckpt)
    raw_metrics = evaluate_checkpoint(config, checkpoint=raw_ckpt).metrics
    assert set(raw_metrics) == set(expected)
    for key, value in expected.items():
        assert raw_metrics[key] == pytest.approx(value, abs=1e-6)


def test_evaluate_checkpoint_evaluates_ema_weights(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    config.data.split = config.data.split.model_copy(update={"test_size": 0.25})
    config.training.max_epochs = 2
    config.callbacks["ema"] = ComponentConfig(target="ema", decay=0.5)
    config.callbacks["checkpoint"] = ComponentConfig(
        target="ModelCheckpoint", monitor="val/loss", mode="min", dirpath=tmp_path / "checkpoints"
    )
    result = run_experiment(config)
    assert result.best_checkpoint is not None

    actual = evaluate_checkpoint(config, checkpoint=result.best_checkpoint).metrics
    assert actual["test/loss"] == pytest.approx(result.metrics["test/loss"], abs=1e-6)


def test_evaluate_checkpoint_fails_fast_on_missing_file_or_missing_test_split(tmp_path: Path) -> None:
    missing_data_cfg = make_config(tmp_path)
    missing_data_cfg.data.source = ComponentConfig(target="table", path=str(tmp_path / "does_not_exist.csv"))
    with pytest.raises(ConfigError, match="Checkpoint file not found"):
        evaluate_checkpoint(missing_data_cfg, checkpoint=tmp_path / "missing.ckpt")

    no_test_cfg = make_config(tmp_path)
    ckpt = tmp_path / "dummy.ckpt"
    ckpt.write_bytes(b"placeholder")
    with pytest.raises(ConfigError, match="non-empty 'test' split"):
        evaluate_checkpoint(no_test_cfg, checkpoint=ckpt)


def test_run_experiment_selects_model_checkpoint_when_on_exception_checkpoint_comes_first(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    assert config.data.split is not None
    config.data.split = config.data.split.model_copy(update={"test_size": 0.25})
    config.training.max_epochs = 2
    config.callbacks = {
        "on_error": ComponentConfig(target="OnExceptionCheckpoint", dirpath=tmp_path / "on_err"),
        "checkpoint": ComponentConfig(
            target="ModelCheckpoint",
            monitor="val/loss",
            mode="min",
            dirpath=tmp_path / "ckpts",
        ),
    }
    result = run_experiment(config)
    assert result.best_checkpoint is not None
    evaluated = evaluate_checkpoint(config, checkpoint=result.best_checkpoint)
    assert evaluated.metrics["test/loss"] == pytest.approx(result.metrics["test/loss"], abs=1e-6)


@pytest.mark.parametrize(
    ("callback_order", "expect_best", "expected_value"),
    [
        (("last", "best"), True, 0.5),
        (("best", "last"), True, 0.5),
        (("last",), False, 0.75),
    ],
)
def test_run_experiment_skips_empty_model_checkpoint_path_for_best_selection(
    tmp_path: Path,
    callback_order: tuple[str, ...],
    expect_best: bool,
    expected_value: float,
) -> None:
    from mlfw.export import Pt2Exporter

    catalog = load_builtin_packages(ComponentCatalog())

    @catalog.registry(Category.HEADS).register("zero")
    def zero_head(in_features: int, out_features: int) -> LinearHead:
        head = LinearHead(in_features, out_features)
        torch.nn.init.zeros_(head.fc.bias)
        return head

    config = make_config(tmp_path)
    (tmp_path / "data.csv").write_text("feature,label,split\n0,1,train\n0,0,val\n0,0,test\n")
    config.data.split = ComponentConfig(target="column", column="split")
    task = config.tasks["label"]
    task.target = "regression"
    task.target_encoder = ComponentConfig(target="continuous", column="label")
    task.head = HeadConfig(target="zero")
    task.metrics = {"mae": MetricConfig(target="MeanAbsoluteError")}
    config.training.optimizer = ComponentConfig(target="SGD", lr=0.25)
    config.training.scheduler = None
    config.training.max_epochs = 2
    config.training = config.training.model_copy(update={"log_every_n_steps": 1})
    config.export = {"pt2": ComponentConfig(target="pt2")}

    candidates = {
        "last": ComponentConfig(target="ModelCheckpoint", save_top_k=0, save_last=True, dirpath=tmp_path / "last"),
        "best": ComponentConfig(
            target="ModelCheckpoint",
            monitor="val/label/mae",
            mode="min",
            dirpath=tmp_path / "best",
            filename="weights",
        ),
    }
    config.callbacks = {name: candidates[name] for name in callback_order}

    result = run_experiment(config, catalog=catalog)
    if expect_best:
        assert result.best_checkpoint == tmp_path / "best" / "weights.ckpt"
        evaluated = evaluate_checkpoint(config, checkpoint=result.best_checkpoint, catalog=catalog)
        assert evaluated.metrics["test/label/mae"] == pytest.approx(expected_value, abs=1e-6)
    else:
        assert result.best_checkpoint is None
    assert result.metrics["test/label/mae"] == pytest.approx(expected_value, abs=1e-6)

    (prediction,) = Pt2Exporter().load(result.exported["pt2"])((torch.zeros(1, 1),))
    assert prediction.item() == pytest.approx(expected_value, abs=1e-6)


def test_evaluate_checkpoint_skips_training_only_components_and_handles_carryover(tmp_path: Path) -> None:
    from collections.abc import Mapping
    from typing import Any, ClassVar

    import numpy as np
    import pandas as pd
    from PIL import Image

    from mlfw.core import InputInfo, Layout, TensorInfo
    from mlfw.models import Model

    catalog = load_builtin_packages(ComponentCatalog())
    pretrained_calls: list[bool] = []

    class _PretrainedStub(Model):
        initial_weight_overrides: ClassVar[dict[str, Any]] = {"pretrained": False}

        def __init__(self, pretrained: bool = True) -> None:
            super().__init__()
            pretrained_calls.append(pretrained)
            self.encoder = torch.nn.Sequential(torch.nn.Linear(1, 2))

        @property
        def feature_info(self) -> dict[str, TensorInfo | None]:
            return {"pooled": TensorInfo(Layout.GLOBAL, 2)}

        def extract_features(self, inputs: Mapping[str, Any]) -> dict[str, torch.Tensor]:
            return {"pooled": self.encoder(inputs["image"].float().mean(dim=(1, 2, 3), keepdim=False).unsqueeze(-1))}

        def resolve_inputs(
            self,
            available_inputs: Mapping[str, InputInfo],
            inputs: object = None,
        ) -> None:
            del available_inputs, inputs

    catalog.registry(Category.MODELS).register("pretrained_eval_stub")(_PretrainedStub)

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    rows = []
    for index in range(8):
        path = img_dir / f"{index}.png"
        Image.fromarray(np.full((8, 8, 3), index * 20, dtype=np.uint8)).save(path)
        rows.append({"image": str(path), "label": "cat" if index % 2 == 0 else "dog"})
    csv_path = tmp_path / "carryover.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    config = ExperimentConfig.model_validate(
        {
            "run": {"name": "eval-carryover", "output_dir": str(tmp_path / "out"), "test": False},
            "data": {
                "source": {"_target_": "table", "path": str(csv_path)},
                "split": {"_target_": "random", "val_size": 0.25, "test_size": 0.25, "seed": 0},
                "inputs": {"image": {"_target_": "image", "column": "image"}},
                "loader": {"batch_size": 2, "num_workers": 0},
            },
            "transforms": {
                "train": {"_target_": "albumentations", "steps": [{"_target_": "ToTensorV2"}]},
                "val": {"_target_": "albumentations", "steps": [{"_target_": "ToTensorV2"}]},
                "test": {"_target_": "albumentations", "steps": [{"_target_": "ToTensorV2"}]},
            },
            "model": {"_target_": "pretrained_eval_stub", "pretrained": True},
            "tasks": {
                "old_cls": {
                    "_target_": "classification",
                    "weight": 0.0,
                    "target_encoder": {"_target_": "label", "column": None, "classes": ["a", "b"]},
                },
                "new_cls": {
                    "_target_": "classification",
                    "target_encoder": {"_target_": "label", "column": "label", "classes": ["cat", "dog"]},
                },
            },
            "training": {"optimizer": {"_target_": "SGD", "lr": 0.01}, "max_epochs": 1},
            "callbacks": {
                "checkpoint": {
                    "_target_": "ModelCheckpoint",
                    "monitor": "val/loss",
                    "mode": "min",
                    "dirpath": str(tmp_path / "checkpoints"),
                },
                "lr_monitor": {"_target_": "LearningRateMonitor"},
            },
        }
    )
    train_cfg = config.model_copy(deep=True)
    train_cfg.callbacks.pop("lr_monitor")
    train_cfg.model = train_cfg.model.model_validate({"_target_": "pretrained_eval_stub", "pretrained": False})
    result = run_experiment(train_cfg, catalog=catalog)
    assert result.best_checkpoint is not None
    assert not any(key.startswith("test/") for key in result.metrics)

    pretrained_calls.clear()
    eval_cfg = config.model_copy(deep=True)
    eval_cfg.run.output_dir = tmp_path / "eval_out"
    metrics = evaluate_checkpoint(eval_cfg, checkpoint=result.best_checkpoint, catalog=catalog).metrics
    assert pretrained_calls == [False]
    assert math.isfinite(metrics["test/loss"])
    assert not (eval_cfg.run.output_dir / "config.yaml").exists()
    assert not (eval_cfg.run.output_dir / "run.log").exists()


def test_evaluate_checkpoint_restores_learnable_loss_parameters(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    config.data.split = config.data.split.model_copy(update={"test_size": 0.25})
    config.tasks["label"] = config.tasks["label"].model_validate(
        {
            "_target_": "metric_learning",
            "embedding_dim": 4,
            "target_encoder": config.tasks["label"].target_encoder.model_dump(by_alias=True),
            "loss": {"_target_": "arcface", "margin": 0.2, "scale": 4.0},
        }
    )
    config.callbacks["checkpoint"] = ComponentConfig(
        target="ModelCheckpoint", monitor="val/loss", mode="min", dirpath=tmp_path / "checkpoints"
    )
    result = run_experiment(config)
    assert result.best_checkpoint is not None

    actual = evaluate_checkpoint(config, checkpoint=result.best_checkpoint).metrics
    assert actual["test/loss"] == pytest.approx(result.metrics["test/loss"], abs=1e-6)

    raw_ckpt = tmp_path / "model_only.pt"
    payload = torch.load(result.best_checkpoint, map_location="cpu", weights_only=True)
    model_only = {
        key.removeprefix("model."): tensor for key, tensor in payload["state_dict"].items() if key.startswith("model.")
    }
    torch.save(model_only, raw_ckpt)
    with pytest.raises(ConfigError, match="does not match ModuleDict"):
        evaluate_checkpoint(config, checkpoint=raw_ckpt)


def test_evaluate_checkpoint_logs_to_configured_tracker(tmp_path: Path) -> None:
    from unit.pipeline.test_tracking import RecordingTracker

    catalog = load_builtin_packages(ComponentCatalog())
    tracker = RecordingTracker()
    catalog.registry(Category.TRACKING).register("record")(lambda: tracker)

    config = make_config(tmp_path)
    config.data.split = config.data.split.model_copy(update={"test_size": 0.25})
    config.callbacks["checkpoint"] = ComponentConfig(
        target="ModelCheckpoint", monitor="val/loss", mode="min", dirpath=tmp_path / "checkpoints"
    )
    result = run_experiment(config, catalog=catalog)
    assert result.best_checkpoint is not None

    config.tracking = {"record": ComponentConfig(target="record")}
    metrics = evaluate_checkpoint(config, checkpoint=result.best_checkpoint, catalog=catalog).metrics
    assert len(tracker.configs) == 1
    assert tracker.finishes == [False]
    assert tracker.points("test/loss") == [(pytest.approx(metrics["test/loss"], abs=1e-6), 0)]


def test_evaluate_checkpoint_restores_persistent_task_buffers_and_allows_raw_config_buffers(tmp_path: Path) -> None:
    catalog = load_builtin_packages(ComponentCatalog())

    class _BufferedScaleLoss(torch.nn.Module):
        scale: torch.Tensor

        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("scale", torch.tensor(1.0))

        def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            if self.training:
                self.scale.fill_(3.0)
            return torch.nn.functional.cross_entropy(logits, targets) * self.scale

    catalog.registry(Category.LOSSES).register("buffered_scale")(_BufferedScaleLoss)

    config = make_config(tmp_path)
    config.data.split = config.data.split.model_copy(update={"test_size": 0.25})
    config.tasks["label"].loss = ComponentConfig(target="buffered_scale")
    config.callbacks["checkpoint"] = ComponentConfig(
        target="ModelCheckpoint", monitor="val/loss", mode="min", dirpath=tmp_path / "checkpoints"
    )
    result = run_experiment(config, catalog=catalog)
    assert result.best_checkpoint is not None

    actual = evaluate_checkpoint(config, checkpoint=result.best_checkpoint, catalog=catalog).metrics
    assert actual["test/loss"] == pytest.approx(result.metrics["test/loss"], abs=1e-6)

    # Built-in loss with a config-only buffer (no nn.Parameter) still works with a raw model-only checkpoint.
    ce_dir = tmp_path / "ce"
    ce_dir.mkdir()
    ce_cfg = make_config(ce_dir)
    ce_cfg.data.split = ce_cfg.data.split.model_copy(update={"test_size": 0.25})
    ce_cfg.tasks["label"].loss = ComponentConfig(target="cross_entropy", weight=[1.0, 2.0])
    ce_cfg.callbacks["checkpoint"] = ComponentConfig(
        target="ModelCheckpoint", monitor="val/loss", mode="min", dirpath=tmp_path / "ce_ckpts"
    )
    ce_result = run_experiment(ce_cfg)
    assert ce_result.best_checkpoint is not None
    raw_ckpt = tmp_path / "ce_raw.pt"
    payload = torch.load(ce_result.best_checkpoint, map_location="cpu", weights_only=True)
    raw_model = {
        key.removeprefix("model."): tensor for key, tensor in payload["state_dict"].items() if key.startswith("model.")
    }
    torch.save(raw_model, raw_ckpt)
    raw_metrics = evaluate_checkpoint(ce_cfg, checkpoint=raw_ckpt).metrics
    assert raw_metrics["test/loss"] == pytest.approx(ce_result.metrics["test/loss"], abs=1e-6)


def test_run_experiment_rejects_invalid_resume_before_overwriting_config_or_starting_tracker(tmp_path: Path) -> None:
    from unit.pipeline.test_tracking import RecordingTracker

    catalog = load_builtin_packages(ComponentCatalog())
    tracker = RecordingTracker()
    catalog.registry(Category.TRACKING).register("record")(lambda: tracker)

    base = make_config(tmp_path)
    base.callbacks["weights_only"] = ComponentConfig(
        target="ModelCheckpoint",
        monitor="val/loss",
        mode="min",
        save_weights_only=True,
        dirpath=tmp_path / "wo_ckpts",
    )
    result = run_experiment(base, catalog=catalog)
    assert result.best_checkpoint is not None
    saved_config = base.run.output_dir / "config.yaml"
    original_yaml = saved_config.read_text(encoding="utf-8")

    # (a) Raw state_dict is rejected.
    raw_ckpt = tmp_path / "raw.pt"
    payload = torch.load(result.best_checkpoint, map_location="cpu", weights_only=True)
    torch.save(
        {k.removeprefix("model."): v for k, v in payload["state_dict"].items() if k.startswith("model.")}, raw_ckpt
    )
    retry_raw = make_config(tmp_path)
    retry_raw.run.resume = raw_ckpt
    retry_raw.tracking = {"record": ComponentConfig(target="record")}
    with pytest.raises(ConfigError, match=r"run\.checkpoint"):
        run_experiment(retry_raw, catalog=catalog)
    assert saved_config.read_text(encoding="utf-8") == original_yaml
    assert not tracker.configs

    # (b) save_weights_only=True checkpoint is rejected.
    retry_wo = make_config(tmp_path)
    retry_wo.run.resume = result.best_checkpoint
    retry_wo.tracking = {"record": ComponentConfig(target="record")}
    with pytest.raises(ConfigError, match=r"run\.checkpoint"):
        run_experiment(retry_wo, catalog=catalog)
    assert saved_config.read_text(encoding="utf-8") == original_yaml
    assert not tracker.configs


def test_carryover_task_with_constructor_loss_is_still_excluded_and_frozen(tmp_path: Path) -> None:
    from mlfw.core import TargetInfo
    from mlfw.pipeline.build import build_experiment
    from mlfw.tasks import ClassificationTask

    catalog = load_builtin_packages(ComponentCatalog())

    class _PreboundLossTask(ClassificationTask):
        def __init__(self, target_info: TargetInfo, weight: float = 1.0) -> None:
            super().__init__(target_info, weight=weight)
            self.set_loss(torch.nn.CrossEntropyLoss())

    catalog.registry(Category.TASKS).register("prebound_cls")(_PreboundLossTask)

    config = make_config(tmp_path)
    config.tasks["old_cls"] = config.tasks["label"].model_validate(
        {
            "_target_": "prebound_cls",
            "weight": 0.0,
            "target_encoder": {"_target_": "label", "column": None, "classes": ["a", "b"]},
        }
    )
    built = build_experiment(config, catalog=catalog)
    assert "old_cls" in built.tasks
    assert "old_cls" not in built.training_module.tasks
    assert any("heads.old_cls" in getattr(cb, "modules", ()) for cb in built.callbacks)

    config.callbacks["anneal_old"] = ComponentConfig(
        target="anneal", task="old_cls", parameter="weight", start=0.0, end=1.0
    )
    with pytest.raises(ConfigError, match="cannot be annealed"):
        build_experiment(config, catalog=catalog)


def test_evaluate_checkpoint_honors_run_seed_and_preserves_rng_on_invalid_config(tmp_path: Path) -> None:
    from typing import Any

    import numpy as np
    import pandas as pd
    from PIL import Image

    from mlfw.core import Layout, TensorInfo
    from mlfw.models import Model

    catalog = load_builtin_packages(ComponentCatalog())

    class _RandomScale:
        def __call__(self, sample: Any) -> Any:
            sample.inputs["image"] = sample.inputs["image"].float() * (0.5 + torch.rand(1).item())
            return sample

    class _MeanModel(Model):
        def __init__(self) -> None:
            super().__init__()
            self.fc = torch.nn.Linear(1, 2)

        @property
        def feature_info(self) -> dict[str, TensorInfo | None]:
            return {"pooled": TensorInfo(Layout.GLOBAL, 1)}

        def extract_features(self, inputs: Any) -> dict[str, torch.Tensor]:
            return {"pooled": inputs["image"].float().mean(dim=(1, 2, 3)).unsqueeze(-1)}

        def resolve_inputs(self, available_inputs: Any, inputs: object = None) -> None:
            del available_inputs, inputs

    catalog.registry(Category.TRANSFORMS).register("random_scale")(_RandomScale)
    catalog.registry(Category.MODELS).register("mean_model")(_MeanModel)

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    rows = []
    for index in range(8):
        path = img_dir / f"{index}.png"
        Image.fromarray(np.full((4, 4, 3), index * 20, dtype=np.uint8)).save(path)
        rows.append({"image": str(path), "label": "cat" if index % 2 == 0 else "dog"})
    csv_path = tmp_path / "data.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    config = ExperimentConfig.model_validate(
        {
            "run": {"name": "eval-seed", "seed": 42, "output_dir": str(tmp_path / "out")},
            "data": {
                "source": {"_target_": "table", "path": str(csv_path)},
                "split": {"_target_": "random", "val_size": 0.25, "test_size": 0.25, "seed": 0},
                "inputs": {"image": {"_target_": "image", "column": "image"}},
                "loader": {"batch_size": 2, "num_workers": 0},
            },
            "transforms": {
                "train": {"_target_": "albumentations", "steps": [{"_target_": "ToTensorV2"}]},
                "val": {"_target_": "albumentations", "steps": [{"_target_": "ToTensorV2"}]},
                "test": [
                    {"_target_": "albumentations", "steps": [{"_target_": "ToTensorV2"}]},
                    {"_target_": "random_scale"},
                ],
            },
            "model": {"_target_": "mean_model"},
            "tasks": {
                "cls": {
                    "_target_": "classification",
                    "target_encoder": {"_target_": "label", "column": "label", "classes": ["cat", "dog"]},
                },
            },
            "training": {"optimizer": {"_target_": "SGD", "lr": 0.01}, "max_epochs": 1},
            "callbacks": {
                "checkpoint": {
                    "_target_": "ModelCheckpoint",
                    "monitor": "val/loss",
                    "mode": "min",
                    "dirpath": str(tmp_path / "ckpts"),
                }
            },
        }
    )
    train_cfg = config.model_copy(deep=True)
    train_cfg.run.test = False
    result = run_experiment(train_cfg, catalog=catalog)
    assert result.best_checkpoint is not None

    torch.manual_seed(1)
    first = evaluate_checkpoint(config, checkpoint=result.best_checkpoint, catalog=catalog).metrics
    torch.manual_seed(99999)
    second = evaluate_checkpoint(config, checkpoint=result.best_checkpoint, catalog=catalog).metrics
    assert first["test/loss"] == pytest.approx(second["test/loss"], abs=1e-6)

    raw_bad = config.model_dump(by_alias=True)
    raw_bad["training"]["precision"] = "16-true"
    bad_cfg = ExperimentConfig.model_validate(raw_bad)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(777)
        before = torch.get_rng_state()
        with pytest.raises(ConfigError, match="precision"):
            evaluate_checkpoint(bad_cfg, checkpoint=result.best_checkpoint, catalog=catalog)
        assert torch.equal(before, torch.get_rng_state())


def test_validate_in_batch_negatives_checks_only_active_stages(tmp_path: Path) -> None:
    from mlfw.pipeline.build import build_experiment, build_test

    catalog = load_builtin_packages(ComponentCatalog())

    class _InBatchLoss(torch.nn.Module):
        uses_in_batch_negatives = True

        def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            return torch.nn.functional.cross_entropy(logits, targets)

    catalog.registry(Category.LOSSES).register("in_batch_stub")(_InBatchLoss)

    def _make_split_cfg(name: str, train: int, val: int, test: int, *, run_test: bool) -> ExperimentConfig:
        rows = ["feature,label,split"]
        for split, count in (("train", train), ("val", val), ("test", test)):
            for i in range(count):
                rows.append(f"{i},{'positive' if i % 2 else 'negative'},{split}")
        csv_path = tmp_path / f"{name}.csv"
        csv_path.write_text("\n".join(rows))
        split_dir = tmp_path / name
        split_dir.mkdir()
        cfg: ExperimentConfig = make_config(split_dir)
        cfg.run.test = run_test
        cfg.data.source = ComponentConfig(target="table", path=str(csv_path))
        cfg.data.split = ComponentConfig(target="column", column="split")
        cfg.data.loader.batch_size = 4
        cfg.data.loader.drop_last = True
        cfg.tasks["label"].loss = ComponentConfig(target="in_batch_stub")
        return cfg

    # train=5, val=3, test=1: fine when run.test=False, fails when run.test=True.
    no_test = _make_split_cfg("no_test", 5, 3, 1, run_test=False)
    assert build_experiment(no_test, catalog=catalog) is not None
    with_test = _make_split_cfg("with_test", 5, 3, 1, run_test=True)
    with pytest.raises(ConfigError, match="Split 'test'"):
        build_experiment(with_test, catalog=catalog)

    # train=5, val=1, test=3: build_test ignores val and succeeds; test=1 fails.
    eval_ok = _make_split_cfg("eval_ok", 5, 1, 3, run_test=True)
    assert build_test(eval_ok, catalog=catalog) is not None
    eval_bad = _make_split_cfg("eval_bad", 5, 3, 1, run_test=True)
    with pytest.raises(ConfigError, match="Split 'test'"):
        build_test(eval_bad, catalog=catalog)


def test_lora_pipeline_cli_freeze_rules_and_warm_start_from_unadapted_checkpoint(tmp_path: Path) -> None:
    pytest.importorskip("peft")
    from typing import Any

    from typer.testing import CliRunner

    from mlfw.cli import app
    from mlfw.models import Model
    from mlfw.pipeline.build import build_experiment

    runner = CliRunner()
    assert runner.invoke(app, ["list", "adapters"]).exit_code == 0
    inspected = runner.invoke(app, ["inspect", "adapters", "lora"], env={"COLUMNS": "140"})
    assert inspected.exit_code == 0
    assert "target_modules" in inspected.stdout
    assert "use_dora" in inspected.stdout
    assert "<framework>" in inspected.stdout

    catalog = load_builtin_packages(ComponentCatalog())

    class _ConvModel(Model):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = torch.nn.Sequential(
                torch.nn.Linear(1, 4, bias=False),
                torch.nn.BatchNorm1d(4),
            )

        @property
        def feature_info(self) -> dict[str, Any]:
            from mlfw.core import Layout, TensorInfo

            return {"pooled": TensorInfo(Layout.GLOBAL, 4)}

        def extract_features(self, inputs: Any) -> dict[str, torch.Tensor]:
            return {"pooled": self.encoder(inputs["features"])}

    catalog.registry(Category.MODELS).register("conv_bn_stub")(_ConvModel)

    # Save an ordinary (unadapted) checkpoint first.
    base_cfg = make_config(tmp_path)
    base_cfg.model = base_cfg.model.model_validate({"_target_": "conv_bn_stub"})
    base_result = run_experiment(base_cfg, catalog=catalog)
    built_base = build_experiment(base_cfg, catalog=catalog)
    plain_ckpt = tmp_path / "plain.pt"
    torch.save({k: v.clone() for k, v in built_base.model.state_dict().items()}, plain_ckpt)
    assert base_result.metrics

    # Warm-start from unadapted checkpoint + LoRA attaches cleanly after loading base weights.
    lora_cfg = make_config(tmp_path)
    lora_cfg.run.output_dir = tmp_path / "lora_warm"
    lora_cfg.run.checkpoint = plain_ckpt
    lora_cfg.model = lora_cfg.model.model_validate(
        {
            "_target_": "conv_bn_stub",
            "adapter": {"_target_": "lora", "module": "encoder", "target_modules": ["0"], "r": 2, "alpha": 4},
        }
    )
    built_lora = build_experiment(lora_cfg, catalog=catalog)
    assert built_lora.adapter is not None

    # Permanent Freeze overlapping adapter is rejected; temporary Freeze(until=1) is allowed.
    perm_freeze = lora_cfg.model_copy(deep=True)
    perm_freeze.callbacks["freeze"] = ComponentConfig(target="freeze", modules="encoder")
    with pytest.raises(ConfigError, match=r"permanently freezes parameters adapted by model\.adapter"):
        build_experiment(perm_freeze, catalog=catalog)

    # Verify temporary Freeze(until=1) keeps frozen BN in eval even after unfreezing LoRA on epoch 1.
    def _fit_and_check_bn(cfg: ExperimentConfig, *, epochs: int) -> None:
        import lightning

        built = build_experiment(cfg, catalog=catalog)
        bn = built.model.get_submodule("encoder.1")
        bn_mean = built.model.get_buffer("encoder.1.running_mean")
        init_mean = bn_mean.detach().clone()
        lightning.Trainer(
            max_epochs=epochs,
            accelerator="cpu",
            callbacks=built.callbacks,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        ).fit(built.training_module, datamodule=built.data)
        assert not bn.training
        torch.testing.assert_close(bn_mean, init_mean)

    temp_freeze = lora_cfg.model_copy(deep=True)
    temp_freeze.training.max_epochs = 2
    temp_freeze.callbacks["freeze"] = ComponentConfig(target="freeze", modules="encoder", until=1)
    _fit_and_check_bn(temp_freeze, epochs=2)

    # train_bn=False keeps frozen BatchNorm running_mean unchanged across training.
    bn_cfg = lora_cfg.model_copy(deep=True)
    bn_cfg.run.checkpoint = None
    bn_cfg.run.output_dir = tmp_path / "lora_bn"
    _fit_and_check_bn(bn_cfg, epochs=1)


def test_adapter_warm_start_freeze_horizon_carryover_and_grouped_conv_export(tmp_path: Path) -> None:
    pytest.importorskip("peft")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    from typing import Any

    from mlfw.core import Layout, TensorInfo
    from mlfw.models import Model
    from mlfw.pipeline.build import build_experiment

    catalog = load_builtin_packages(ComponentCatalog())

    class _NestedStub(Model):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = torch.nn.Sequential(torch.nn.Linear(1, 4, bias=False))

        @property
        def feature_info(self) -> dict[str, Any]:
            return {"pooled": TensorInfo(Layout.GLOBAL, 4)}

        def extract_features(self, inputs: Any) -> dict[str, torch.Tensor]:
            return {"pooled": self.encoder(inputs["features"])}

    class _GroupedStub(Model):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = torch.nn.Sequential(torch.nn.Conv2d(4, 4, 1, groups=2))

        @property
        def feature_info(self) -> dict[str, Any]:
            return {"pooled": TensorInfo(Layout.GLOBAL, 4)}

        def extract_features(self, inputs: Any) -> dict[str, torch.Tensor]:
            x = inputs["features"].view(-1, 1, 1, 1).expand(-1, 4, 1, 1)
            return {"pooled": self.encoder(x).mean(dim=(2, 3))}

    catalog.registry(Category.MODELS).register("nested_adapter_stub")(_NestedStub)
    catalog.registry(Category.MODELS).register("grouped_stub")(_GroupedStub)

    # 1. Warm-start from an adapted LoRA checkpoint (both exact and with allow_missing for a new head).
    base_cfg = make_config(tmp_path)
    base_cfg.model = base_cfg.model.model_validate(
        {
            "_target_": "nested_adapter_stub",
            "adapter": {"_target_": "lora", "module": "encoder", "target_modules": ["0"], "r": 2, "alpha": 4},
        }
    )
    built_adapted = build_experiment(base_cfg, catalog=catalog)
    adapted_ckpt = tmp_path / "adapted.pt"
    torch.save({k: v.clone() for k, v in built_adapted.model.state_dict().items()}, adapted_ckpt)

    warm_cfg = base_cfg.model_copy(deep=True)
    warm_cfg.run.checkpoint = adapted_ckpt
    warm_cfg.run.output_dir = tmp_path / "warm_adapted"
    assert build_experiment(warm_cfg, catalog=catalog).adapter is not None

    # Warm-start into a model with a second head using allow_missing.
    warm_new_head = warm_cfg.model_copy(deep=True)
    warm_new_head.run.allow_missing = ("heads.extra",)
    warm_new_head.tasks["extra"] = warm_new_head.tasks["label"].model_copy(deep=True)
    assert build_experiment(warm_new_head, catalog=catalog).adapter is not None

    # 2. Freeze(until=max_epochs) and Freeze(until=0.9) with max_epochs=2 effectively freeze adapter forever.
    for until_val in (2, 0.9):
        frozen_cfg = base_cfg.model_copy(deep=True)
        frozen_cfg.training.max_epochs = 2
        frozen_cfg.callbacks["freeze"] = ComponentConfig(target="freeze", modules="encoder", until=until_val)
        with pytest.raises(ConfigError, match=r"permanently freezes parameters adapted by model\.adapter"):
            build_experiment(frozen_cfg, catalog=catalog)

    # 3. Adapter targeting a carry-over head is rejected.
    carry_cfg = make_config(tmp_path)
    carry_cfg.model = carry_cfg.model.model_validate(
        {
            "_target_": "nested_adapter_stub",
            "adapter": {"_target_": "lora", "module": "heads.old", "target_modules": ["fc"], "r": 2, "alpha": 4},
        }
    )
    carry_cfg.tasks["old"] = carry_cfg.tasks["label"].model_copy(
        update={
            "weight": 0.0,
            "target_encoder": ComponentConfig(target="label", column=None, classes=["c0", "c1"]),
            "loss": None,
            "metrics": {},
            "lr": None,
        }
    )
    with pytest.raises(ConfigError, match=r"cannot adapt carry-over head 'heads\.old'"):
        build_experiment(carry_cfg, catalog=catalog)

    # 4. Grouped Conv2d LoRA with export configured fails fast before training.
    grouped_cfg = make_config(tmp_path)
    grouped_cfg.model = grouped_cfg.model.model_validate(
        {
            "_target_": "grouped_stub",
            "adapter": {"_target_": "lora", "module": "encoder", "target_modules": ["0"], "r": 2, "alpha": 4},
        }
    )
    grouped_cfg.export["pt2"] = ComponentConfig(target="pt2")
    with pytest.raises(ConfigError, match="cannot merge grouped convolution"):
        build_experiment(grouped_cfg, catalog=catalog)


def test_log_summary_rounds_to_three_sig_digits_and_filters() -> None:
    from collections.abc import Mapping
    from types import SimpleNamespace
    from typing import cast

    from mlfw.core import Stage
    from mlfw.pipeline.experiment import _log_summary
    from mlfw.training import TrackerLogger, TrainingModule

    logged: list[dict[str, float]] = []

    class _StubLogger:
        def log_summary(self, metrics: Mapping[str, float]) -> None:
            logged.append(dict(metrics))

    stub_module = SimpleNamespace(hidden_metric_keys=lambda: {"test/breed/f1_0"})
    raw = {
        "train/loss": 1.2345,
        "val/loss": 0.5678,
        "test/loss": 0.00041234,
        "test/breed/accuracy": 0.87654,
        "test/breed/f1_0": 0.91,
        "test/age/mae": 12.345,
        "test/age/pearson": float("nan"),
        "test/zero": -0.000000001 * 0.0,
    }
    _log_summary(
        raw,
        stage=Stage.TEST,
        module=cast(TrainingModule, stub_module),
        loggers=[cast(TrackerLogger, _StubLogger())],
    )
    assert logged == [
        {
            "age/mae": 12.3,
            "breed/accuracy": 0.877,
            "loss": 0.000412,
            "zero": 0.0,
        }
    ]


def test_run_experiment_and_evaluate_checkpoint_log_summary_metrics(tmp_path: Path) -> None:
    from collections.abc import Mapping

    from mlfw.core import SummaryTracker
    from unit.pipeline.test_tracking import RecordingTracker

    class _SummaryRecordingTracker(RecordingTracker, SummaryTracker):
        def __init__(self) -> None:
            super().__init__()
            self.summaries: list[dict[str, float]] = []

        def log_summary(self, metrics: Mapping[str, float]) -> None:
            self.summaries.append(dict(metrics))

    def _run(name: str, *, run_test: bool, test_size: float) -> tuple[_SummaryRecordingTracker, Path | None]:
        tracker = _SummaryRecordingTracker()
        catalog = load_builtin_packages(ComponentCatalog())
        catalog.registry(Category.TRACKING).register("record_summary")(lambda: tracker)
        run_root = tmp_path / name
        run_root.mkdir()
        cfg = make_config(run_root)
        cfg.run.test = run_test
        cfg.data.split = cfg.data.split.model_copy(update={"test_size": test_size})
        cfg.tasks["label"].metrics["per_class_f1"] = MetricConfig(target="MulticlassF1Score", average="none")
        cfg.callbacks["ckpt"] = ComponentConfig(
            target="ModelCheckpoint", monitor="val/loss", dirpath=cfg.run.output_dir
        )
        cfg.tracking["team"] = ComponentConfig(target="record_summary")
        result = run_experiment(cfg, catalog=catalog)
        return tracker, result.best_checkpoint

    # 1. run.test=True with test split -> test metrics without prefix, no per-class leaves.
    tracker_test, best_ckpt = _run("with_test", run_test=True, test_size=0.25)
    assert len(tracker_test.summaries) == 1
    assert "loss" in tracker_test.summaries[0]
    assert not any(key.startswith("test/") for key in tracker_test.summaries[0])
    assert not any("per_class_f1" in key for key in tracker_test.summaries[0])
    assert best_ckpt is not None

    # 2. run.test=True without test split -> falls back to val metrics without prefix.
    tracker_val, _ = _run("val_fallback", run_test=True, test_size=0.0)
    assert len(tracker_val.summaries) == 1
    assert "loss" in tracker_val.summaries[0]
    assert not any(key.startswith("val/") for key in tracker_val.summaries[0])

    # 3. run.test=False -> no summary logged.
    tracker_off, _ = _run("no_test", run_test=False, test_size=0.25)
    assert tracker_off.summaries == []

    # 4. Standalone mlfw test (evaluate_checkpoint) logs test summary metrics.
    eval_tracker = _SummaryRecordingTracker()
    eval_catalog = load_builtin_packages(ComponentCatalog())
    eval_catalog.registry(Category.TRACKING).register("record_summary")(lambda: eval_tracker)
    eval_cfg = make_config(tmp_path / "with_test")
    eval_cfg.data.split = eval_cfg.data.split.model_copy(update={"test_size": 0.25})
    eval_cfg.tasks["label"].metrics["per_class_f1"] = MetricConfig(target="MulticlassF1Score", average="none")
    eval_cfg.tracking["team"] = ComponentConfig(target="record_summary")
    evaluate_checkpoint(eval_cfg, checkpoint=best_ckpt, catalog=eval_catalog)
    assert len(eval_tracker.summaries) == 1
    assert "loss" in eval_tracker.summaries[0]
    assert not any(key.startswith("test/") for key in eval_tracker.summaries[0])
    assert not any("per_class_f1" in key for key in eval_tracker.summaries[0])


def test_run_experiment_rejects_export_collision_with_input_checkpoint(tmp_path: Path) -> None:
    base = make_config(tmp_path)
    base.callbacks["checkpoint"] = ComponentConfig(
        target="ModelCheckpoint",
        monitor="val/loss",
        mode="min",
        dirpath=tmp_path / "src_ckpts",
    )
    trained = run_experiment(base)
    assert trained.best_checkpoint is not None

    export_run_dir = tmp_path / "export_run"
    colliding_ckpt = export_run_dir / "export" / "model.pt2"
    colliding_ckpt.parent.mkdir(parents=True, exist_ok=True)
    payload = torch.load(trained.best_checkpoint, map_location="cpu", weights_only=True)
    raw_model = {k.removeprefix("model."): v for k, v in payload["state_dict"].items() if k.startswith("model.")}
    torch.save(raw_model, colliding_ckpt)
    original_bytes = colliding_ckpt.read_bytes()

    cfg = make_config(tmp_path)
    cfg.run.output_dir = export_run_dir
    cfg.run.checkpoint = colliding_ckpt
    cfg.export = {"pt2": ComponentConfig(target="pt2")}

    with pytest.raises(ConfigError, match=r"would overwrite the input checkpoint.*run\.output_dir"):
        run_experiment(cfg)
    assert colliding_ckpt.read_bytes() == original_bytes


def test_run_experiment_restores_logging_when_run_log_is_directory(tmp_path: Path) -> None:
    root = logging.getLogger()
    handlers_before = list(root.handlers)
    saved_level = root.level
    cfg = make_config(tmp_path)
    (cfg.run.output_dir / "run.log").mkdir(parents=True)

    root.setLevel(logging.WARNING)
    try:
        with pytest.raises(IsADirectoryError):
            run_experiment(cfg)
        assert root.handlers == handlers_before
        assert root.level == logging.WARNING
    finally:
        root.setLevel(saved_level)


def test_evaluate_checkpoint_reads_weighted_task_checkpoint_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = make_config(tmp_path)
    assert cfg.data.split is not None
    cfg.data.split = cfg.data.split.model_copy(update={"test_size": 0.25})
    cfg.tasks["label"].loss = ComponentConfig(target="cross_entropy", weight=[1.0, 2.0])
    cfg.callbacks["checkpoint"] = ComponentConfig(
        target="ModelCheckpoint",
        monitor="val/loss",
        mode="min",
        dirpath=tmp_path / "ckpts",
    )
    trained = run_experiment(cfg)
    assert trained.best_checkpoint is not None

    load_calls = 0
    orig_load = torch.load

    def _spy_load(*args: object, **kwargs: object) -> object:
        nonlocal load_calls
        load_calls += 1
        return orig_load(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(torch, "load", _spy_load)
    metrics = evaluate_checkpoint(cfg, checkpoint=trained.best_checkpoint).metrics
    assert load_calls == 1
    assert metrics["test/loss"] == pytest.approx(trained.metrics["test/loss"], abs=1e-6)


def test_run_experiment_attaches_extra_callbacks(tmp_path: Path) -> None:
    import lightning
    from lightning.pytorch.callbacks import Callback

    events: list[str] = []

    class RecordingCallback(Callback):
        def on_fit_start(self, trainer: lightning.Trainer, pl_module: lightning.LightningModule) -> None:
            del trainer, pl_module
            events.append("fit_start")

        def on_fit_end(self, trainer: lightning.Trainer, pl_module: lightning.LightningModule) -> None:
            del trainer, pl_module
            events.append("fit_end")

    config = make_config(tmp_path)
    run_experiment(config, extra_callbacks=[RecordingCallback()])
    assert events == ["fit_start", "fit_end"]
