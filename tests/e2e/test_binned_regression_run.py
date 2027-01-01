"""End-to-end tests for BinnedRegressionTask (scalar & multi-output, loss swapping, and metric views)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image

from mlfw.config import load_config
from mlfw.pipeline import run_experiment
from mlfw.pipeline.build import build_experiment
from mlfw.tasks import Task

pytestmark = pytest.mark.e2e


def _write_regression_dataset(root: Path, *, num_samples: int = 16) -> Path:
    rows = []
    for index in range(num_samples):
        filename = f"sample_{index}.png"
        shade = int((index / max(num_samples - 1, 1)) * 255)
        image = np.full((16, 16, 3), shade, dtype=np.uint8)
        Image.fromarray(image).save(root / filename)
        age = float((index * 7) % 101)
        rows.append(
            {
                "path": filename,
                "age": age,
                "yaw": -90.0 + (index / max(num_samples - 1, 1)) * 180.0,
                "pitch": -45.0 + (index / max(num_samples - 1, 1)) * 90.0,
                "roll": 90.0 - (index / max(num_samples - 1, 1)) * 180.0,
            },
        )
    csv_path = root / "regression.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return csv_path


def _base_experiment_dict(root: Path, csv_path: Path, *, name: str, tasks: dict[str, Any]) -> dict[str, Any]:
    return {
        "run": {"name": name, "seed": 11, "output_dir": str(root / f"out_{name}")},
        "data": {
            "source": {"_target_": "table", "path": str(csv_path)},
            "split": {"_target_": "random", "val_size": 0.25, "test_size": 0.25, "seed": 11},
            "inputs": {"image": {"_target_": "image", "column": "path", "root_dir": str(root)}},
            "loader": {"batch_size": 4, "num_workers": 0},
        },
        "transforms": {
            "train": {"_target_": "albumentations", "steps": [{"_target_": "Normalize"}, {"_target_": "ToTensorV2"}]},
            "val": {"_target_": "albumentations", "steps": [{"_target_": "Normalize"}, {"_target_": "ToTensorV2"}]},
            "test": {"_target_": "albumentations", "steps": [{"_target_": "Normalize"}, {"_target_": "ToTensorV2"}]},
        },
        "model": {"_target_": "timm", "model_name": "resnet18", "pretrained": False},
        "tasks": tasks,
        "training": {
            "optimizer": {"_target_": "SGD", "lr": 0.05},
            "max_epochs": 1,
            "num_sanity_val_steps": 1,
            "limit_train_batches": 1,
            "limit_val_batches": 1,
            "limit_test_batches": 1,
            "accelerator": "cpu",
            "devices": 1,
            "enable_checkpointing": False,
        },
    }


def test_binned_regression_yaml_swaps_two_hot_to_hl_gauss_plus_expectation_and_views(tmp_path: Path) -> None:
    csv_path = _write_regression_dataset(tmp_path, num_samples=16)

    # 1. Baseline: continuous -> binned_regression -> two_hot -> MAE.
    two_hot_yaml = tmp_path / "two_hot.yaml"
    two_hot_raw = _base_experiment_dict(
        tmp_path,
        csv_path,
        name="two-hot",
        tasks={
            "age": {
                "_target_": "binned_regression",
                "num_bins": 21,
                "target_encoder": {"_target_": "continuous", "column": "age", "value_range": [0.0, 100.0]},
                "loss": {"_target_": "two_hot"},
                "metrics": {"mae": {"_target_": "MeanAbsoluteError"}},
            },
        },
    )
    two_hot_yaml.write_text(yaml.safe_dump(two_hot_raw), encoding="utf-8")
    two_hot_result = run_experiment(load_config(two_hot_yaml))
    assert "val/age/mae" in two_hot_result.metrics
    assert "test/age/mae" in two_hot_result.metrics

    # 2. Swap only loss to hl_gauss + expectation (Huber distance) and add bin-accuracy views on the same head.
    hl_yaml = tmp_path / "hl_gauss.yaml"
    hl_raw = _base_experiment_dict(
        tmp_path,
        csv_path,
        name="hl-gauss",
        tasks={
            "age": {
                "_target_": "binned_regression",
                "num_bins": 21,
                "target_encoder": {"_target_": "continuous", "column": "age", "value_range": [0.0, 100.0]},
                "loss": {
                    "_target_": "composite",
                    "losses": {
                        "hl_gauss": {"_target_": "hl_gauss"},
                        "expectation": {
                            "_target_": "expectation",
                            "distance": {"_target_": "huber", "delta": 2.0},
                        },
                    },
                    "weights": {"hl_gauss": 1.0, "expectation": 0.5},
                },
                "metrics": {
                    "mae": {"_target_": "MeanAbsoluteError"},
                    "acc": {"_target_": "MulticlassAccuracy", "average": "micro", "view": "bins"},
                    "top2": {"_target_": "MulticlassAccuracy", "average": "micro", "top_k": 2, "view": "bins"},
                },
            },
        },
    )
    hl_yaml.write_text(yaml.safe_dump(hl_raw), encoding="utf-8")
    hl_config = load_config(hl_yaml)

    built = build_experiment(hl_config)
    batch = next(iter(built.data.val_dataloader()))
    raw_out = built.training_module.model(batch.inputs)
    assert raw_out.outputs["age"].shape == (4, 21)
    assert cast(Task, built.training_module.tasks["age"]).predict(raw_out.outputs["age"]).shape == (4, 1)

    hl_result = run_experiment(hl_config)
    for key in (
        "val/age/loss_hl_gauss",
        "val/age/loss_expectation",
        "val/age/mae",
        "val/age/acc",
        "val/age/top2",
        "test/age/mae",
        "test/age/acc",
        "test/age/top2",
    ):
        assert key in hl_result.metrics
        assert np.isfinite(hl_result.metrics[key])
    expected_val_loss = hl_result.metrics["val/age/loss_hl_gauss"] + 0.5 * hl_result.metrics["val/age/loss_expectation"]
    assert hl_result.metrics["val/age/loss"] == pytest.approx(expected_val_loss, rel=1e-4)


def test_binned_regression_multi_output_pipeline(tmp_path: Path) -> None:
    csv_path = _write_regression_dataset(tmp_path, num_samples=16)

    pose_yaml = tmp_path / "pose.yaml"
    pose_raw = _base_experiment_dict(
        tmp_path,
        csv_path,
        name="pose",
        tasks={
            "pose": {
                "_target_": "binned_regression",
                "num_bins": 11,
                "target_encoder": {
                    "_target_": "continuous",
                    "column": ["yaw", "pitch", "roll"],
                    "value_range": [-90.0, 90.0],
                },
                "loss": {
                    "_target_": "composite",
                    "losses": {
                        "two_hot": {"_target_": "two_hot"},
                        "expectation": {"_target_": "expectation"},
                    },
                    "weights": {"two_hot": 1.0, "expectation": 0.5},
                },
                "metrics": {
                    "mae": {"_target_": "MeanAbsoluteError"},
                    "acc": {"_target_": "MulticlassAccuracy", "average": "micro", "view": "bins"},
                },
            },
        },
    )
    pose_yaml.write_text(yaml.safe_dump(pose_raw), encoding="utf-8")
    pose_config = load_config(pose_yaml)

    built = build_experiment(pose_config)
    batch = next(iter(built.data.val_dataloader()))
    raw_out = built.training_module.model(batch.inputs)
    assert raw_out.outputs["pose"].shape == (4, 33)
    assert cast(Task, built.training_module.tasks["pose"]).predict(raw_out.outputs["pose"]).shape == (4, 3)

    pose_result = run_experiment(pose_config)
    for key in ("val/pose/mae_0", "val/pose/mae_1", "val/pose/mae_2", "val/pose/acc"):
        assert key in pose_result.metrics
        assert np.isfinite(pose_result.metrics[key])
