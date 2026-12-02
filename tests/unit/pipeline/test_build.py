"""Tests for experiment assembly."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import pandas as pd
import pytest
import torch
from torch import nn

from mlfw.config import ExperimentConfig
from mlfw.core import ConfigError, InputEncoder, InputInfo, Modality, Stage
from mlfw.models import CompositeModel
from mlfw.pipeline.build import build_experiment


class _VectorEncoder(InputEncoder):
    def __init__(self, column: str) -> None:
        self.column = column

    def describe(self, name: str) -> InputInfo:
        return InputInfo(name=name, modality=Modality.TEXT)

    def load(self, row: Mapping[str, Any]) -> float:
        return float(row[self.column])

    def encode(self, value: float) -> torch.Tensor:
        return torch.tensor([value], dtype=torch.float32)


class _TinyBackbone(nn.Module):
    num_features = 1

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs


def make_config(tmp_path: Path) -> ExperimentConfig:
    csv_path = tmp_path / "data.csv"
    pd.DataFrame(
        {
            "feature": [-2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0] * 2,
            "label": ["negative"] * 8 + ["positive"] * 8,
        },
    ).to_csv(csv_path, index=False)
    return ExperimentConfig.model_validate(
        {
            "run": {"output_dir": tmp_path / "run"},
            "data": {
                "source": {"_target_": "table", "path": csv_path},
                "split": {"_target_": "random", "val_size": 0.25, "seed": 0},
                "inputs": {"features": {"_target_": f"{__name__}._VectorEncoder", "column": "feature"}},
                "loader": {"batch_size": 4, "num_workers": 0},
            },
            "model": {"backbone": {"_target_": f"{__name__}._TinyBackbone"}},
            "tasks": {
                "label": {
                    "_target_": "classification",
                    "target_encoder": {"_target_": "label", "column": "label"},
                    "metrics": {"accuracy": {"_target_": "MulticlassAccuracy"}},
                },
            },
            "training": {
                "optimizer": {"_target_": "SGD", "lr": 0.05},
                "scheduler": {"_target_": "StepLR", "step_size": 1},
                "max_epochs": 1,
                "accelerator": "cpu",
                "devices": 1,
            },
        },
    )


def test_build_prepares_data_and_assembles_heads_metrics_and_optimization(tmp_path: Path) -> None:
    built = build_experiment(make_config(tmp_path))

    assert built.data.dataset_info.targets["label"].num_classes == 2
    assert built.data.dataset_info.split_sizes[Stage.TRAIN] == 12
    head = cast(CompositeModel, built.training_module.model).heads["label"]
    assert isinstance(head, nn.Linear)
    assert (head.in_features, head.out_features) == (1, 2)
    metric_ids = {id(built.training_module.metrics[stage]["label"]["accuracy"]) for stage in Stage}
    assert len(metric_ids) == 3

    optimizer_config = built.training_module.configure_optimizers()
    optimizer = optimizer_config["optimizer"]
    scheduler = optimizer_config["lr_scheduler"]["scheduler"]
    assert scheduler.optimizer is optimizer
    optimized_parameters = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
    assert optimized_parameters == {id(parameter) for parameter in built.training_module.parameters()}


@pytest.mark.parametrize("unsupported", ["multi_input", "task_lr", "tracking", "export"])
def test_build_rejects_unsupported_features_before_fitting(tmp_path: Path, unsupported: str) -> None:
    config = make_config(tmp_path)
    if unsupported == "multi_input":
        config.data.inputs["other"] = config.data.inputs["features"]
        match = "exactly one input"
    elif unsupported == "task_lr":
        config.tasks["label"].lr = 0.01
        match = "per-task learning rates"
    elif unsupported == "tracking":
        config.tracking["backend"] = config.training.optimizer
        match = "tracking"
    else:
        config.export["onnx"] = config.training.optimizer
        match = "export"

    with pytest.raises(ConfigError, match=match):
        build_experiment(config)
