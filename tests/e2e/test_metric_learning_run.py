"""End-to-end tests for open-set MetricLearningTask and closed-set CosineHead + CosineArcFaceLoss."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from PIL import Image

from mlfw.config import load_config
from mlfw.core import ConfigError
from mlfw.losses import ArcFaceLoss
from mlfw.pipeline import run_experiment
from mlfw.pipeline.build import build_experiment

pytestmark = pytest.mark.e2e


def _write_identity_dataset(root: Path, *, num_identities: int = 8, per_identity: int = 3) -> Path:
    rows = []
    for identity_idx in range(num_identities):
        for sample_idx in range(per_identity):
            filename = f"id{identity_idx}_{sample_idx}.png"
            value = (identity_idx * 25 + sample_idx * 5) % 255
            image = np.full((16, 16, 3), value, dtype=np.uint8)
            Image.fromarray(image).save(root / filename)
            rows.append({"path": filename, "identity": f"person_{identity_idx}"})
    csv_path = root / "identities.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return csv_path


def test_open_set_metric_learning_e2e_with_grouped_split_and_retrieval_metrics(tmp_path: Path) -> None:
    # per_identity=4 with batch_size=2 puts 2 samples of one identity in the first val batch (sanity check).
    csv_path = _write_identity_dataset(tmp_path, num_identities=8, per_identity=4)
    config_path = tmp_path / "metric_learning.yaml"
    raw = {
        "run": {"name": "ml-e2e", "seed": 7, "output_dir": str(tmp_path / "out")},
        "data": {
            "source": {"_target_": "table", "path": str(csv_path)},
            "split": {"_target_": "group", "column": "identity", "val_size": 0.25, "test_size": 0.25, "seed": 7},
            "inputs": {"image": {"_target_": "image", "column": "path", "root_dir": str(tmp_path)}},
            "loader": {"batch_size": 2, "num_workers": 0},
        },
        "transforms": {
            "train": {"_target_": "albumentations", "steps": [{"_target_": "Normalize"}, {"_target_": "ToTensorV2"}]},
            "val": {"_target_": "albumentations", "steps": [{"_target_": "Normalize"}, {"_target_": "ToTensorV2"}]},
            "test": {"_target_": "albumentations", "steps": [{"_target_": "Normalize"}, {"_target_": "ToTensorV2"}]},
        },
        "model": {"_target_": "timm", "model_name": "resnet18", "pretrained": False},
        "tasks": {
            "identity": {
                "_target_": "metric_learning",
                "embedding_dim": 16,
                "target_encoder": {"_target_": "identity", "column": "identity"},
                "loss": {"_target_": "arcface", "margin": 0.4, "scale": 32.0},
                "metrics": {
                    "recall_at_1": {"_target_": "recall_at_k", "k": 1},
                    "map": {"_target_": "map"},
                    "verification": {"_target_": "verification"},
                },
            },
        },
        "training": {
            "optimizer": {"_target_": "SGD", "lr": 0.05},
            "max_epochs": 1,
            "num_sanity_val_steps": 1,
            "accelerator": "cpu",
            "devices": 1,
            "enable_checkpointing": False,
        },
    }
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    config = load_config(config_path)

    # Verify prototypes are trained while model heads emit raw embedding_dim vectors.
    built = build_experiment(config)
    task_loss = built.training_module.tasks["identity"].loss
    assert isinstance(task_loss, ArcFaceLoss)
    prototypes_before = task_loss.prototypes.detach().clone()
    batch = next(iter(built.data.train_dataloader()))
    step_loss = built.training_module.training_step(batch, 0)
    step_loss.backward()
    assert task_loss.prototypes.grad is not None
    assert torch.equal(task_loss.prototypes.detach(), prototypes_before)

    result = run_experiment(config)
    assert "train/identity/recall_at_1" not in result.metrics
    assert result.metrics["train/identity/loss"] > 0.0
    for stage in ("val", "test"):
        assert 0.0 <= result.metrics[f"{stage}/identity/recall_at_1"] <= 1.0
        assert 0.0 <= result.metrics[f"{stage}/identity/map"] <= 1.0
        assert 0.0 <= result.metrics[f"{stage}/identity/verification/best_balanced_accuracy"] <= 1.0
        assert -1.0 <= result.metrics[f"{stage}/identity/verification/threshold"] <= 1.0


def test_closed_set_classification_e2e_with_cosine_head_and_cosine_arcface(tmp_path: Path) -> None:
    csv_path = _write_identity_dataset(tmp_path, num_identities=4, per_identity=4)
    config_path = tmp_path / "cosine_cls.yaml"
    raw: dict[str, Any] = {
        "run": {"name": "cosine-cls", "seed": 7, "output_dir": str(tmp_path / "out_cls")},
        "data": {
            "source": {"_target_": "table", "path": str(csv_path)},
            "split": {"_target_": "stratified", "column": "identity", "val_size": 0.25, "test_size": 0.25, "seed": 7},
            "inputs": {"image": {"_target_": "image", "column": "path", "root_dir": str(tmp_path)}},
            "loader": {"batch_size": 4, "num_workers": 0},
        },
        "transforms": {
            "train": {"_target_": "albumentations", "steps": [{"_target_": "Normalize"}, {"_target_": "ToTensorV2"}]},
            "val": {"_target_": "albumentations", "steps": [{"_target_": "Normalize"}, {"_target_": "ToTensorV2"}]},
            "test": {"_target_": "albumentations", "steps": [{"_target_": "Normalize"}, {"_target_": "ToTensorV2"}]},
        },
        "model": {"_target_": "timm", "model_name": "resnet18", "pretrained": False},
        "tasks": {
            "identity": {
                "_target_": "classification",
                "target_encoder": {
                    "_target_": "label",
                    "column": "identity",
                    "classes": ["person_0", "person_1", "person_2", "person_3"],
                },
                "head": {"_target_": "cosine", "embedding_dim": 16},
                "loss": {"_target_": "cosine_arcface", "margin": 0.4, "scale": 32.0},
                "metrics": {"accuracy": {"_target_": "MulticlassAccuracy"}},
            },
        },
        "training": {
            "optimizer": {"_target_": "SGD", "lr": 0.05},
            "max_epochs": 1,
            "num_sanity_val_steps": 1,
            "accelerator": "cpu",
            "devices": 1,
            "enable_checkpointing": False,
        },
    }
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    result = run_experiment(load_config(config_path))
    for stage in ("train", "val", "test"):
        assert result.metrics[f"{stage}/identity/loss"] > 0.0
        assert 0.0 <= result.metrics[f"{stage}/identity/accuracy"] <= 1.0

    # CosineArcFaceLoss without CosineHead (default LinearHead) must fail fast at build time.
    raw["tasks"]["identity"].pop("head")
    bad_path = tmp_path / "bad_cosine_cls.yaml"
    bad_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ConfigError, match="outputs cosines"):
        build_experiment(load_config(bad_path))
