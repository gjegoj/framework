"""Real no-network classification runs."""

import math
import os
import subprocess
from collections.abc import Callable
from pathlib import Path

import lightning
import pytest
import timm
import torch
from typer.testing import CliRunner

from mlfw.callbacks import MetricsProgressBar
from mlfw.cli import app
from mlfw.config import BatchTransformConfig, ComponentConfig, MetricConfig, load_config
from mlfw.core import Batch, Category, ComponentCatalog, RunResult, Stage
from mlfw.pipeline import run_experiment
from mlfw.pipeline.bootstrap import load_builtin_packages

pytestmark = pytest.mark.e2e


def test_classification_run_updates_weights_and_saves_complete_checkpoint(
    classification_config: Callable[[], Path],
) -> None:
    config_path = classification_config()
    config = load_config(config_path)
    lightning.seed_everything(config.run.seed)
    initial_backbone = timm.create_model(num_classes=0, **config.model.extra_kwargs()).state_dict()

    result = run_experiment(config)

    assert result.best_checkpoint is not None and result.best_checkpoint.is_file()
    assert math.isfinite(result.metrics["train/loss"])
    assert math.isfinite(result.metrics["val/loss"])
    assert math.isfinite(result.metrics["test/loss"])
    for stage in ("train", "val", "test"):
        assert 0.0 <= result.metrics[f"{stage}/shade/accuracy"] <= 1.0

    checkpoint = torch.load(result.best_checkpoint, map_location="cpu", weights_only=False)
    state = checkpoint["state_dict"]
    assert any(name.startswith("model.encoder.") for name in state)
    assert any(name.startswith("model.heads.shade.") for name in state)
    assert not torch.equal(state["model.encoder.conv1.weight"], initial_backbone["conv1.weight"])


def test_cli_train_runs_same_config_and_installed_command_is_available(
    classification_config: Callable[[], Path],
) -> None:
    config_path = classification_config()
    result = CliRunner().invoke(app, ["train", str(config_path)])

    assert result.exit_code == 0, result.output
    assert "best.ckpt" in result.output
    run_log = (config_path.parent / "output" / "run.log").read_text(encoding="utf-8")
    assert "Resolved config:" in run_log
    assert "Final metrics:" not in run_log

    duplicate = CliRunner().invoke(app, ["train", str(config_path), "run.seed=43"])
    assert duplicate.exit_code == 1, duplicate.output
    assert "run.output_dir" in duplicate.output
    assert "run.resume" in duplicate.output
    assert (config_path.parent / "output" / "run.log").read_text(encoding="utf-8") == run_log

    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    installed = subprocess.run(["mlfw", "--help"], capture_output=True, text=True, env=env, check=False)
    assert installed.returncode == 0, installed.stderr
    for command in ("train", "validate", "list", "inspect", "schema", "export"):
        assert command in installed.stdout


class _RecordTargetDtype(lightning.Callback):
    """Test spy recording whether targets arrived as soft floats per stage and epoch."""

    def __init__(self) -> None:
        super().__init__()
        self.train_by_epoch: dict[int, list[bool]] = {}
        self.val_soft: list[bool] = []
        self.test_soft: list[bool] = []

    def on_train_batch_start(
        self,
        trainer: lightning.Trainer,
        pl_module: lightning.LightningModule,
        batch: Batch,
        batch_idx: int,
    ) -> None:
        del pl_module, batch_idx
        target = batch.targets["shade"]
        if len(target) >= 2:
            self.train_by_epoch.setdefault(trainer.current_epoch, []).append(target.is_floating_point())

    def on_validation_batch_start(
        self,
        trainer: lightning.Trainer,
        pl_module: lightning.LightningModule,
        batch: Batch,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        del pl_module, batch_idx, dataloader_idx
        if trainer.sanity_checking:
            return
        self.val_soft.append(batch.targets["shade"].is_floating_point())

    def on_test_batch_start(
        self,
        trainer: lightning.Trainer,
        pl_module: lightning.LightningModule,
        batch: Batch,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        del trainer, pl_module, batch_idx, dataloader_idx
        self.test_soft.append(batch.targets["shade"].is_floating_point())


def _catalog_with_callback(name: str, instance: lightning.Callback) -> ComponentCatalog:
    catalog = load_builtin_packages(ComponentCatalog())
    catalog.registry(Category.CALLBACKS).register(name)(lambda: instance)
    return catalog


def test_classification_run_applies_mixup_until_cutoff_and_keeps_eval_clean(
    classification_config: Callable[[], Path],
) -> None:
    config = load_config(classification_config())
    config.training.max_epochs = 3
    config.transforms.batch = BatchTransformConfig(target="MixUp", alpha=1.0, p=1.0, until=2)
    spy = _RecordTargetDtype()
    config.callbacks["spy"] = ComponentConfig(target="record_dtype")

    result = run_experiment(config, catalog=_catalog_with_callback("record_dtype", spy))

    assert spy.train_by_epoch[0] and all(spy.train_by_epoch[0])
    assert spy.train_by_epoch[1] and all(spy.train_by_epoch[1])
    assert spy.train_by_epoch[2] and not any(spy.train_by_epoch[2])
    assert spy.val_soft and not any(spy.val_soft)
    assert spy.test_soft and not any(spy.test_soft)
    assert math.isfinite(result.metrics["train/loss"])
    assert math.isfinite(result.metrics["val/loss"])
    assert math.isfinite(result.metrics["test/loss"])


class _FreezeObserver(lightning.Callback):
    """Records encoder and head snapshots at the end of each training epoch."""

    def __init__(self) -> None:
        super().__init__()
        self.initial_encoder_weight: torch.Tensor | None = None
        self.initial_bn_mean: torch.Tensor | None = None
        self.initial_head_weight: torch.Tensor | None = None
        self.encoder_changed_by_epoch: dict[int, bool] = {}
        self.bn_changed_by_epoch: dict[int, bool] = {}
        self.head_changed_by_epoch: dict[int, bool] = {}

    def on_fit_start(self, trainer: lightning.Trainer, pl_module: lightning.LightningModule) -> None:
        del trainer
        self.initial_encoder_weight = pl_module.get_parameter("model.encoder.conv1.weight").detach().clone()
        self.initial_bn_mean = pl_module.get_buffer("model.encoder.bn1.running_mean").detach().clone()
        self.initial_head_weight = pl_module.get_parameter("model.heads.shade.fc.weight").detach().clone()

    def on_train_epoch_end(self, trainer: lightning.Trainer, pl_module: lightning.LightningModule) -> None:
        assert self.initial_encoder_weight is not None
        assert self.initial_bn_mean is not None
        assert self.initial_head_weight is not None
        epoch = trainer.current_epoch
        self.encoder_changed_by_epoch[epoch] = not torch.equal(
            pl_module.get_parameter("model.encoder.conv1.weight").detach(),
            self.initial_encoder_weight,
        )
        self.bn_changed_by_epoch[epoch] = not torch.equal(
            pl_module.get_buffer("model.encoder.bn1.running_mean").detach(),
            self.initial_bn_mean,
        )
        self.head_changed_by_epoch[epoch] = not torch.equal(
            pl_module.get_parameter("model.heads.shade.fc.weight").detach(),
            self.initial_head_weight,
        )


def test_classification_run_freezes_encoder_and_bn_until_target_epoch_then_unfreezes(
    classification_config: Callable[[], Path],
) -> None:
    config = load_config(classification_config())
    config.training.max_epochs = 3
    config.callbacks["freeze"] = ComponentConfig(target="freeze", modules="encoder", until=2, train_bn=False)
    spy = _FreezeObserver()
    config.callbacks["observer"] = ComponentConfig(target="freeze_observer")

    result = run_experiment(config, catalog=_catalog_with_callback("freeze_observer", spy))

    # Epochs 0 and 1: encoder weights and BN running stats stay frozen while head trains.
    assert spy.encoder_changed_by_epoch[0] is False
    assert spy.encoder_changed_by_epoch[1] is False
    assert spy.bn_changed_by_epoch[0] is False
    assert spy.bn_changed_by_epoch[1] is False
    assert spy.head_changed_by_epoch[0] is True
    assert spy.head_changed_by_epoch[1] is True
    # Epoch 2: encoder and BN unfreeze and update.
    assert spy.encoder_changed_by_epoch[2] is True
    assert spy.bn_changed_by_epoch[2] is True
    assert math.isfinite(result.metrics["test/loss"])


def test_classification_run_with_ema_saves_averaged_and_raw_states_and_evaluates_ema(
    classification_config: Callable[[], Path],
) -> None:
    config = load_config(classification_config())
    config.training.max_epochs = 2
    config.callbacks["ema"] = ComponentConfig(target="ema", decay=0.5)

    result = run_experiment(config)

    assert result.best_checkpoint is not None and result.best_checkpoint.is_file()
    saved = torch.load(result.best_checkpoint, map_location="cpu", weights_only=False)
    assert "current_model_state" in saved
    assert "averaging_state" in saved
    assert not torch.equal(
        saved["state_dict"]["model.heads.shade.fc.weight"],
        saved["current_model_state"]["model.heads.shade.fc.weight"],
    )
    assert math.isfinite(result.metrics["val/loss"])
    assert math.isfinite(result.metrics["test/loss"])


def test_classification_run_freeze_ema_and_weights_only_checkpoint_saves_exact_ema_weights(
    classification_config: Callable[[], Path],
    tmp_path: Path,
) -> None:
    config_path = classification_config()

    def _build(save_weights_only: bool, tag: str) -> RunResult:
        cfg = load_config(config_path)
        cfg.run.output_dir = tmp_path / tag
        cfg.training.max_epochs = 3
        cfg.callbacks = {
            "freeze": ComponentConfig(target="freeze", modules="encoder", until=2, train_bn=False),
            "ema": ComponentConfig(target="ema", decay=0.5),
            "checkpoint": ComponentConfig(
                target="ModelCheckpoint",
                dirpath=str(tmp_path / tag / "ckpts"),
                filename="best",
                monitor="val/loss",
                mode="min",
                save_last=True,
                save_weights_only=save_weights_only,
            ),
        }
        return run_experiment(cfg)

    full_res = _build(save_weights_only=False, tag="full")
    wo_res = _build(save_weights_only=True, tag="weights_only")
    assert full_res.best_checkpoint is not None
    assert wo_res.best_checkpoint is not None

    full_best = torch.load(full_res.best_checkpoint, map_location="cpu", weights_only=True)
    wo_best = torch.load(wo_res.best_checkpoint, map_location="cpu", weights_only=True)
    full_last = torch.load(tmp_path / "full/ckpts/last.ckpt", map_location="cpu", weights_only=True)
    wo_last = torch.load(tmp_path / "weights_only/ckpts/last.ckpt", map_location="cpu", weights_only=True)

    # weights_only=True omits optimizer/callback/raw state yet keeps the exact EMA weights.
    assert "optimizer_states" not in wo_best
    assert "current_model_state" not in wo_best
    assert "callbacks" not in wo_best
    assert full_last["epoch"] == 2
    assert full_last["global_step"] == 9
    assert wo_last["epoch"] == full_last["epoch"]
    assert wo_last["global_step"] == full_last["global_step"]
    for key in ("model.encoder.conv1.weight", "model.encoder.bn1.running_mean", "model.heads.shade.fc.weight"):
        torch.testing.assert_close(wo_best["state_dict"][key], full_best["state_dict"][key])
        torch.testing.assert_close(wo_last["state_dict"][key], full_last["state_dict"][key])

    # After epoch-2 unfreeze, both encoder and head EMA weights differ from raw weights.
    assert not torch.equal(
        full_last["state_dict"]["model.heads.shade.fc.weight"],
        full_last["current_model_state"]["model.heads.shade.fc.weight"],
    )
    assert not torch.equal(
        full_last["state_dict"]["model.encoder.conv1.weight"],
        full_last["current_model_state"]["model.encoder.conv1.weight"],
    )
    assert wo_res.metrics["test/loss"] == pytest.approx(full_res.metrics["test/loss"])


def test_classification_run_with_metrics_progress_bar_auto_enables_and_hides_per_class(
    classification_config: Callable[[], Path],
) -> None:
    config = load_config(classification_config())
    # Drop explicit enable_progress_bar to verify run_experiment enables it automatically for ProgressBar callbacks.
    training_data = config.training.model_dump(by_alias=True)
    training_data.pop("enable_progress_bar", None)
    config.training = config.training.model_validate(training_data)
    config.training.max_epochs = 2
    config.tasks["shade"].metrics["per_class_f1"] = MetricConfig(target="MulticlassF1Score", average="none")

    bar = MetricsProgressBar()
    config.callbacks["progress"] = ComponentConfig(target="capture_progress")
    config.callbacks["model_summary"] = ComponentConfig(target="model_summary", max_depth=3)
    config.callbacks["freeze"] = ComponentConfig(target="freeze", modules="encoder", until=1)
    config.callbacks["ema"] = ComponentConfig(target="ema", decay=0.9, after=1)
    config.callbacks["anneal"] = ComponentConfig(
        target="anneal",
        task="shade",
        parameter="label_smoothing",
        start=0.1,
        end=0.0,
    )
    config.transforms.batch = BatchTransformConfig(target="CutMix", alpha=1.0, p=0.5, until=1)
    result = run_experiment(config, catalog=_catalog_with_callback("capture_progress", bar))

    history = bar.history
    assert (Stage.TRAIN, "loss") in history.current
    assert (Stage.VAL, "loss") in history.current
    assert (Stage.TEST, "loss") in history.current
    assert (Stage.VAL, "shade/accuracy") in history.current
    assert history.higher_is_better("shade/accuracy") is True
    assert history.higher_is_better("loss") is False
    assert not any("per_class_f1" in series for _, series in history.current)
    assert not any("label_smoothing" in series for _, series in history.current)
    assert result.metrics["schedule/shade/label_smoothing"] == pytest.approx(0.0)
    assert math.isfinite(result.metrics["test/loss"])
    run_log = (result.run_dir / "run.log").read_text(encoding="utf-8")
    assert "Metric" in run_log
    assert "shade/accuracy" in run_log
    assert "\x1b[" not in run_log
