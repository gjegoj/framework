"""End-to-end verification of per-task LRs, schedulers, LR monitoring, and checkpoint resume."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sized
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import lightning
import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from PIL import Image
from torch import Tensor, nn

from mlfw.config import ComponentConfig, ExperimentConfig, load_config
from mlfw.core import (
    Category,
    ComponentCatalog,
    Curve,
    ExperimentTracker,
    InputInfo,
    Layout,
    Matrix,
    Modality,
    Stage,
    TensorInfo,
)
from mlfw.data import InputEncoder
from mlfw.models import FeatureKey, Head, Model
from mlfw.pipeline import load_builtin_packages, run_experiment
from mlfw.pipeline.build import build_experiment

pytestmark = pytest.mark.e2e


class _RecordingTracker(ExperimentTracker):
    def __init__(self) -> None:
        self.scalars: list[tuple[str, float, int]] = []

    def start(self, config: Any) -> None:
        return None

    def log_scalar(self, key: str, value: float, *, step: int, class_series: tuple[str, str] | None = None) -> None:
        self.scalars.append((key, value, step))

    def log_curve(self, title: str, series: str, curve: Curve, *, step: int) -> None:
        return None

    def log_matrix(self, title: str, matrix: Matrix, *, step: int) -> None:
        return None

    def finish(self, *, failed: bool) -> None:
        return None


class _TinyEncoderModel(Model):
    """Deterministic tiny encoder with shared backbone + optional shared projection."""

    def __init__(self, *, freeze_backbone: bool = False) -> None:
        super().__init__()
        self.backbone = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 8))
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad_(False)

    @property
    def feature_info(self) -> dict[str, TensorInfo]:
        return {FeatureKey.POOLED: TensorInfo(layout=Layout.GLOBAL, channels=8)}

    def extract_features(self, inputs: Any) -> dict[str, Tensor]:
        return {FeatureKey.POOLED: self.backbone(inputs["image"])}


def _write_multitask_dataset(tmp_path: Path, n_train: int = 8, n_val: int = 4) -> tuple[Path, Path]:
    img_dir = tmp_path / "imgs"
    img_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []
    for index in range(n_train + n_val):
        filename = f"{index}.png"
        value = 30 + (index % 4) * 50
        Image.fromarray(np.full((8, 8, 3), value, dtype=np.uint8)).save(img_dir / filename)
        rows.append(
            {
                "img": filename,
                "species": "cat" if index % 2 == 0 else "dog",
                "identity": f"id_{index % 3}",
                "split": "train" if index < n_train else "val",
            }
        )
    csv_path = tmp_path / "data.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return csv_path, img_dir


def _multitask_config(
    tmp_path: Path,
    *,
    task_order: tuple[str, str] = ("species", "identity"),
    freeze_backbone: bool = False,
    optimizer: dict[str, Any] | None = None,
    scheduler: dict[str, Any] | None = None,
    max_epochs: int = 1,
    batch_size: int = 4,
    extra_training: dict[str, Any] | None = None,
    callbacks: dict[str, Any] | None = None,
    tracking: dict[str, Any] | None = None,
) -> ExperimentConfig:
    csv_path, img_dir = _write_multitask_dataset(tmp_path)
    task_defs: dict[str, dict[str, Any]] = {
        "species": {
            "_target_": "classification",
            "target_encoder": {"_target_": "label", "column": "species", "classes": ["cat", "dog"]},
        },
        "identity": {
            "_target_": "metric_learning",
            "embedding_dim": 4,
            "lr": 0.2,
            "target_encoder": {"_target_": "label", "column": "identity", "classes": ["id_0", "id_1", "id_2"]},
            "loss": {"_target_": "arcface"},
        },
    }
    raw: dict[str, Any] = {
        "run": {"name": "opt-test", "seed": 11, "output_dir": str(tmp_path / "out")},
        "data": {
            "source": {"_target_": "table", "path": str(csv_path)},
            "split": {"_target_": "column", "column": "split"},
            "inputs": {"image": {"_target_": "image", "column": "img", "root_dir": str(img_dir)}},
            "loader": {"batch_size": batch_size, "num_workers": 0, "pin_memory": False},
        },
        "transforms": {
            stage: {
                "_target_": "albumentations",
                "steps": [
                    {"_target_": "Normalize", "mean": [0.0, 0.0, 0.0], "std": [1.0, 1.0, 1.0]},
                    {"_target_": "ToTensorV2"},
                ],
            }
            for stage in ("train", "val")
        },
        "model": {
            "_target_": f"{__name__}._TinyEncoderModel",
            "freeze_backbone": freeze_backbone,
            "projection": {"_target_": "linear", "out_features": 6},
        },
        "tasks": {name: task_defs[name] for name in task_order},
        "training": {
            "optimizer": optimizer or {"_target_": "SGD", "lr": 0.02},
            "scheduler": scheduler,
            "max_epochs": max_epochs,
            "accelerator": "cpu",
            "devices": 1,
            "num_sanity_val_steps": 0,
            **(extra_training or {}),
        },
        "callbacks": callbacks or {},
        "tracking": tracking or {},
    }
    return ExperimentConfig.model_validate(raw)


def test_per_task_lr_applies_exact_sgd_step_to_head_and_arcface_prototypes_independent_of_task_order(
    tmp_path: Path,
) -> None:
    for task_order in (("species", "identity"), ("identity", "species")):
        config = _multitask_config(tmp_path / "_".join(task_order), task_order=task_order, batch_size=8, max_epochs=1)
        lightning.seed_everything(config.run.seed)
        built = build_experiment(config)
        module = built.training_module
        optimizer = module.configure_optimizers()
        assert isinstance(optimizer, torch.optim.SGD)

        batch = next(iter(built.data.train_dataloader()))
        before = {name: param.detach().clone() for name, param in module.named_parameters()}

        optimizer.zero_grad()
        loss = module.training_step(batch, 0)
        loss.backward()
        grads = {
            name: param.grad.detach().clone() for name, param in module.named_parameters() if param.grad is not None
        }
        optimizer.step()

        base_lr, task_lr = 0.02, 0.2
        for name, param in module.named_parameters():
            if name not in grads:
                continue
            expected_lr = task_lr if name.startswith(("model.heads.identity.", "tasks.identity.")) else base_lr
            expected = before[name] - expected_lr * grads[name]
            torch.testing.assert_close(param.detach(), expected, rtol=1e-5, atol=1e-6)
        assert "tasks.identity.loss.prototypes" in grads
        assert "model.heads.identity.fc.weight" in grads
        assert "model.projection.fc.weight" in grads


def test_one_cycle_lr_ratio_monitor_clearml_grouping_and_frozen_shared_under_adamw(tmp_path: Path) -> None:
    catalog = load_builtin_packages(ComponentCatalog())
    tracker = _RecordingTracker()
    catalog.registry(Category.TRACKING).register("record")(lambda: tracker)

    config = _multitask_config(
        tmp_path,
        freeze_backbone=True,
        optimizer={"_target_": "AdamW", "lr": 0.02, "weight_decay": 0.1},
        scheduler={"_target_": "OneCycleLR", "interval": "step"},
        max_epochs=2,
        batch_size=4,
        extra_training={"log_every_n_steps": 1},
        callbacks={"lr_monitor": {"_target_": "LearningRateMonitor"}},
        tracking={"rec": {"_target_": "record"}},
    )

    lightning.seed_everything(config.run.seed)
    built = build_experiment(config, catalog=catalog)
    initial_backbone = {
        name: param.detach().clone()
        for name, param in built.training_module.model.backbone.named_parameters()  # type: ignore[union-attr]
    }

    recorded_steps: list[dict[str, float]] = []

    class _StepProbe(lightning.Callback):
        def on_before_optimizer_step(self, trainer: Any, pl_module: Any, optimizer: Any) -> None:
            recorded_steps.append({str(group["name"]): float(group["lr"]) for group in optimizer.param_groups})

    catalog.registry(Category.CALLBACKS).register("probe")(_StepProbe)
    config.callbacks["probe"] = ComponentConfig(target="probe")
    config.callbacks["checkpoint"] = ComponentConfig(
        target="ModelCheckpoint", dirpath=tmp_path / "ckpts", filename="last", save_last=True, save_top_k=0
    )

    run_experiment(config, catalog=catalog)

    # Compare against native PyTorch OneCycleLR so a stopped scheduler cannot pass via constant ratios.
    ref_opt = torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=0.02)
    ref_sched = torch.optim.lr_scheduler.OneCycleLR(ref_opt, max_lr=0.02, total_steps=4)
    expected_shared_lrs: list[float] = []
    for _ in range(4):
        expected_shared_lrs.append(float(ref_opt.param_groups[0]["lr"]))
        ref_opt.step()
        ref_sched.step()

    assert len(recorded_steps) == 4  # 2 epochs * 2 batches/epoch
    assert [step["shared"] for step in recorded_steps] == pytest.approx(expected_shared_lrs, rel=1e-5)
    for step_lrs in recorded_steps:
        assert step_lrs["identity"] == pytest.approx(10.0 * step_lrs["shared"], rel=1e-5)
        assert step_lrs["species"] == pytest.approx(step_lrs["shared"], rel=1e-5)

    # LearningRateMonitor logged lr/shared, lr/species, lr/identity (single group namespace "lr")
    lr_keys = {key for key, _, _ in tracker.scalars if key.startswith("lr/")}
    assert lr_keys == {"lr/shared", "lr/species", "lr/identity"}

    # Verify frozen backbone parameters stayed bit-identical despite AdamW(weight_decay=0.1)
    ckpt = torch.load(tmp_path / "ckpts" / "last.ckpt", map_location="cpu", weights_only=False)
    for name, expected in initial_backbone.items():
        torch.testing.assert_close(ckpt["state_dict"][f"model.backbone.{name}"], expected, rtol=0, atol=0)

    # Confirm ClearML routes all lr/* keys onto one "lr" chart with group series
    from mlfw.tracking import ClearMLTracker

    fake_task = Mock(id="t1")
    clearml = ClearMLTracker("proj", "run")
    clearml._task = fake_task
    for key, value, step in tracker.scalars:
        if key.startswith("lr/"):
            clearml.log_scalar(key, value, step=step)
    titles = {call.kwargs["title"] for call in fake_task.get_logger.return_value.report_scalar.call_args_list}
    series = {call.kwargs["series"] for call in fake_task.get_logger.return_value.report_scalar.call_args_list}
    assert titles == {"lr"}
    assert series == {"shared", "species", "identity"}


def test_shipped_cosine_config_cli_max_epochs_override_resizes_t_max(
    tmp_path: Path,
    classification_config: Callable[[], Path],
) -> None:
    # Reuse generated local image data with the shipped configs/classification.yaml
    generated = yaml.safe_load(classification_config().read_text(encoding="utf-8"))
    shipped = Path(__file__).resolve().parents[2] / "configs" / "classification.yaml"
    config = load_config(
        shipped,
        overrides=[
            f"run.output_dir={tmp_path / 'out'}",
            f"data.source.path={generated['data']['source']['path']}",
            f"data.inputs.image.root_dir={generated['data']['inputs']['image']['root_dir']}",
            "data.inputs.image.column=path",
            "data.split={_target_: column, column: split}",
            "vars.target_column=label",
            "tasks.label.target_encoder.classes=[dark,bright]",
            "vars.image_size=[16,16]",
            "vars.batch_size=4",
            "training.max_epochs=2",
            "training.accelerator=cpu",
            "training.devices=1",
            "callbacks.progress=null",
            "training.num_sanity_val_steps=0",
        ],
    )
    assert config.training.scheduler is not None
    assert "T_max" not in config.training.scheduler.extra_kwargs()

    epoch_lrs: list[float] = []

    class _EpochLRProbe(lightning.Callback):
        def on_train_epoch_start(self, trainer: Any, pl_module: Any) -> None:
            epoch_lrs.append(float(trainer.optimizers[0].param_groups[0]["lr"]))

    catalog = load_builtin_packages(ComponentCatalog())
    catalog.registry(Category.CALLBACKS).register("lr_probe")(_EpochLRProbe)
    config.callbacks["probe"] = ComponentConfig(target="lr_probe")
    run_experiment(config, catalog=catalog)

    # With T_max=2 (from training.max_epochs=2): epoch 0 -> lr0, epoch 1 -> lr0 * 0.5 * (1 + cos(pi/2)) = 0.5 * lr0
    lr0 = float(config.training.optimizer.extra_kwargs()["lr"])
    assert len(epoch_lrs) == 2
    assert epoch_lrs[0] == pytest.approx(lr0)
    assert epoch_lrs[1] == pytest.approx(0.5 * lr0, rel=1e-5)


@pytest.mark.parametrize("interval", ["step", "epoch"])
def test_warmup_cosine_checkpoint_resume_matches_uninterrupted_run(tmp_path: Path, interval: str) -> None:
    def _build_and_run(
        run_dir: Path,
        *,
        stop_after_epoch: int | None = None,
        ckpt_path: Path | None = None,
    ) -> tuple[list[list[float]], dict[str, Tensor]]:
        cfg = _multitask_config(
            tmp_path / "data_shared",
            optimizer={"_target_": "SGD", "lr": 0.05},
            scheduler={"_target_": "warmup_cosine", "interval": interval, "warmup_ratio": 0.25, "min_lr_ratio": 0.1},
            max_epochs=4,
            batch_size=4,
        )
        cfg.run.output_dir = run_dir
        lightning.seed_everything(cfg.run.seed)
        built = build_experiment(cfg)
        # Keep batch order identical across uninterrupted and resumed runs.
        train_dataset = built.data._datasets[Stage.TRAIN]
        assert isinstance(train_dataset, Sized)
        built.data._train_sampler = torch.utils.data.SequentialSampler(train_dataset)
        seen_lrs: list[list[float]] = []

        class _Probe(lightning.Callback):
            def on_before_optimizer_step(self, trainer: Any, pl_module: Any, optimizer: Any) -> None:
                seen_lrs.append([float(group["lr"]) for group in optimizer.param_groups])

            def on_train_epoch_end(self, trainer: Any, pl_module: Any) -> None:
                if stop_after_epoch is not None and trainer.current_epoch == stop_after_epoch:
                    trainer.should_stop = True

        ckpt_cb = lightning.pytorch.callbacks.ModelCheckpoint(dirpath=run_dir / "ckpts", save_last=True, save_top_k=0)
        trainer = lightning.Trainer(
            default_root_dir=run_dir,
            callbacks=[_Probe(), ckpt_cb],
            logger=False,
            **cfg.training.trainer_kwargs(),
        )
        trainer.fit(built.training_module, datamodule=built.data, ckpt_path=str(ckpt_path) if ckpt_path else None)
        state = {k: v.detach().clone() for k, v in built.training_module.state_dict().items()}
        return seen_lrs, state

    full_lrs, full_state = _build_and_run(tmp_path / f"full_{interval}")
    part1_lrs, _ = _build_and_run(tmp_path / f"part1_{interval}", stop_after_epoch=1)
    part2_lrs, resumed_state = _build_and_run(
        tmp_path / f"part2_{interval}",
        ckpt_path=tmp_path / f"part1_{interval}" / "ckpts" / "last.ckpt",
    )

    assert len(part1_lrs) == 4
    assert len(part2_lrs) == 4
    # Confirm the uninterrupted run actually warmed up from start_lr_ratio to peak and decayed.
    shared_lrs = [step[0] for step in full_lrs]
    assert shared_lrs[0] == pytest.approx(0.05 * 0.01, rel=1e-5)
    assert max(shared_lrs) == pytest.approx(0.05, rel=1e-5)
    assert shared_lrs[-1] < 0.05
    torch.testing.assert_close(torch.tensor(part1_lrs + part2_lrs), torch.tensor(full_lrs), rtol=1e-6, atol=1e-8)
    for key, expected in full_state.items():
        torch.testing.assert_close(resumed_state[key], expected, rtol=1e-5, atol=1e-6)


class _ScalarEncoder(InputEncoder):
    def __init__(self, column: str) -> None:
        self.column = column

    def describe(self, name: str) -> InputInfo:
        return InputInfo(name=name, modality=Modality.TEXT)

    def load(self, row: Mapping[str, Any]) -> float:
        return float(row[self.column])

    def encode(self, value: float) -> Tensor:
        return torch.tensor([value], dtype=torch.float32)


class _ZeroBiasModel(Model):
    """Deterministic zero-initialized bias model for verifying plateau LR reductions."""

    def __init__(self) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1))

    @property
    def feature_info(self) -> dict[str, TensorInfo]:
        return {FeatureKey.POOLED: TensorInfo(layout=Layout.GLOBAL, channels=1)}

    def extract_features(self, inputs: Any) -> dict[str, Tensor]:
        x = next(iter(inputs.values()))
        return {FeatureKey.POOLED: x.new_zeros((x.shape[0], 1)) + self.bias}


class _IdentityHead(Head):
    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()

    def forward(self, features: Tensor) -> Tensor:
        return features


def test_reduce_lr_on_plateau_with_aligned_validation_frequency(tmp_path: Path) -> None:
    csv_path = tmp_path / "plateau.csv"
    pd.DataFrame(
        {
            "x": [0.0, 0.0, 0.0, 0.0],
            "y": [0.0, 0.0, 1.0, 1.0],
            "split": ["train", "train", "val", "val"],
        }
    ).to_csv(csv_path, index=False)

    recorded_epoch_lrs: list[float] = []

    class _LRProbe(lightning.Callback):
        def on_before_optimizer_step(self, trainer: Any, pl_module: Any, optimizer: Any) -> None:
            recorded_epoch_lrs.append(float(optimizer.param_groups[0]["lr"]))

    catalog = load_builtin_packages(ComponentCatalog())
    catalog.registry(Category.CALLBACKS).register("plateau_probe")(_LRProbe)

    config = ExperimentConfig.model_validate(
        {
            "run": {"name": "plateau-test", "output_dir": tmp_path / "out", "seed": 7},
            "data": {
                "source": {"_target_": "table", "path": csv_path},
                "split": {"_target_": "column", "column": "split"},
                "inputs": {"x": {"_target_": f"{__name__}._ScalarEncoder", "column": "x"}},
                "loader": {"batch_size": 2, "num_workers": 0},
            },
            "model": {"_target_": f"{__name__}._ZeroBiasModel"},
            "tasks": {
                "score": {
                    "_target_": "regression",
                    "target_encoder": {"_target_": "continuous", "column": "y"},
                    "head": {"_target_": f"{__name__}._IdentityHead"},
                    "loss": {"_target_": "L1Loss"},
                }
            },
            "training": {
                "optimizer": {"_target_": "SGD", "lr": 0.05},
                "scheduler": {
                    "_target_": "ReduceLROnPlateau",
                    "monitor": "val/loss",
                    "mode": "min",
                    "factor": 0.5,
                    "patience": 0,
                    "frequency": 2,
                },
                "max_epochs": 6,
                "check_val_every_n_epoch": 2,
                "accelerator": "cpu",
                "devices": 1,
                "enable_progress_bar": False,
                "num_sanity_val_steps": 0,
            },
            "callbacks": {"probe": {"_target_": "plateau_probe"}},
        }
    )
    result = run_experiment(config, catalog=catalog)
    assert result.metrics["val/loss"] == pytest.approx(1.0)
    # Val runs on epochs 2 and 4 with constant val/loss=1.0; patience=0 halves LR before epoch 5.
    assert recorded_epoch_lrs == pytest.approx([0.05, 0.05, 0.05, 0.05, 0.025, 0.025])
