"""Tests for experiment assembly."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import pandas as pd
import pytest
import torch
from PIL import Image
from torch import nn

from mlfw.config import ExperimentConfig
from mlfw.core import ComponentCatalog, ConfigError, InputEncoder, InputInfo, Modality, Stage
from mlfw.data import TableDataset
from mlfw.models import CompositeModel
from mlfw.pipeline.build import build_experiment
from mlfw.transforms import AlbumentationsPipeline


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
                    "target_encoder": {"_target_": "label", "column": "label", "classes": ["negative", "positive"]},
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
    lr_scheduler = optimizer_config["lr_scheduler"]
    assert lr_scheduler["scheduler"].optimizer is optimizer
    assert lr_scheduler["interval"] == "epoch"
    assert "monitor" not in lr_scheduler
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


def test_build_supports_isolated_catalog_and_unseeded_albumentations_pipeline(tmp_path: Path) -> None:
    img_path = tmp_path / "img.png"
    Image.new("RGB", (8, 8), color=(10, 20, 30)).save(img_path)
    csv_path = tmp_path / "img.csv"
    pd.DataFrame({"img": ["img.png", "img.png", "img.png", "img.png"], "label": ["a", "a", "b", "b"]}).to_csv(
        csv_path,
        index=False,
    )
    config = ExperimentConfig.model_validate(
        {
            "run": {"seed": 7, "output_dir": tmp_path / "run"},
            "data": {
                "source": {"_target_": "table", "path": csv_path},
                "split": {"_target_": "random", "val_size": 0.5, "seed": 0},
                "inputs": {"image": {"_target_": "image", "column": "img", "root_dir": tmp_path}},
                "loader": {"batch_size": 2, "num_workers": 0},
            },
            "transforms": {
                "train": {
                    "_target_": "albumentations",
                    "steps": [{"_target_": "HorizontalFlip", "p": 0.5}, {"_target_": "ToTensorV2"}],
                },
                "val": {"_target_": "albumentations", "steps": [{"_target_": "ToTensorV2"}]},
            },
            "model": {"backbone": {"_target_": f"{__name__}._TinyBackbone"}},
            "tasks": {
                "label": {
                    "_target_": "classification",
                    "target_encoder": {"_target_": "label", "column": "label", "classes": ["a", "b"]},
                },
            },
            "training": {
                "optimizer": {"_target_": "SGD", "lr": 0.01},
                "max_epochs": 1,
                "accelerator": "cpu",
                "devices": 1,
            },
        },
    )

    isolated = ComponentCatalog()
    built = build_experiment(config, catalog=isolated)

    train_dataset = built.data.train_dataloader().dataset
    assert isinstance(train_dataset, TableDataset)
    train_pipeline = train_dataset._transforms[0]
    assert isinstance(train_pipeline, AlbumentationsPipeline)
    assert "seed" not in train_pipeline.compose_kwargs
    assert train_pipeline.inputs == ("image",)


def test_build_wires_data_aux_without_leaking_into_model_inputs(tmp_path: Path) -> None:
    Image.new("RGB", (8, 8), color=(10, 20, 30)).save(tmp_path / "img.png")
    Image.new("L", (8, 8), color=1).save(tmp_path / "roi.png")
    csv_path = tmp_path / "aux.csv"
    pd.DataFrame(
        {
            "img": ["img.png"] * 4,
            "roi": ["roi.png"] * 4,
            "factor": [1.5] * 4,
            "label": ["a", "a", "b", "b"],
        },
    ).to_csv(csv_path, index=False)

    config = ExperimentConfig.model_validate(
        {
            "run": {"seed": 7, "output_dir": tmp_path / "run"},
            "data": {
                "source": {"_target_": "table", "path": csv_path},
                "split": {"_target_": "random", "val_size": 0.5, "seed": 0},
                "inputs": {"image": {"_target_": "image", "column": "img", "root_dir": tmp_path}},
                "aux": {
                    "roi_mask": {"_target_": "mask", "column": "roi", "root_dir": tmp_path},
                    "factor": {"_target_": "raw", "column": "factor"},
                },
                "loader": {"batch_size": 2, "num_workers": 0},
            },
            "transforms": {
                "train": {"_target_": "albumentations", "steps": [{"_target_": "ToTensorV2"}]},
                "val": {"_target_": "albumentations", "steps": [{"_target_": "ToTensorV2"}]},
            },
            "model": {"backbone": {"_target_": f"{__name__}._TinyBackbone"}},
            "tasks": {
                "label": {
                    "_target_": "classification",
                    "target_encoder": {"_target_": "label", "column": "label", "classes": ["a", "b"]},
                },
            },
            "training": {"optimizer": {"_target_": "SGD", "lr": 0.01}, "max_epochs": 1},
        },
    )

    built = build_experiment(config)
    assert set(built.data.dataset_info.inputs) == {"image"}
    train_dataset = built.data.train_dataloader().dataset
    assert isinstance(train_dataset, TableDataset)
    train_pipeline = train_dataset._transforms[0]
    assert isinstance(train_pipeline, AlbumentationsPipeline)
    assert train_pipeline.aux_masks == ("roi_mask",)

    batch = next(iter(built.data.train_dataloader()))
    assert set(batch.inputs) == {"image"}


def test_build_validates_components_before_loading_data(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    config.data.source = config.data.source.model_validate({"_target_": "table", "path": tmp_path / "missing.csv"})
    config.training.optimizer = config.training.optimizer.model_validate({"_target_": "SGD", "lrr": 0.01})

    with pytest.raises(ConfigError, match=r"\[training\.optimizer\].*lrr"):
        build_experiment(config)


def test_build_transforms_binds_shared_separate_and_mask_aligned_pipelines(tmp_path: Path) -> None:
    from mlfw.data import ImageEncoder, LabelEncoder, MaskEncoder, MaskInputEncoder
    from mlfw.pipeline.bootstrap import load_builtin_packages
    from mlfw.pipeline.build import _build_transforms

    catalog = ComponentCatalog()
    load_builtin_packages(catalog)
    base = make_config(tmp_path)

    # Mask encoders in data.inputs fail fast until multi-input mask routing is implemented
    with pytest.raises(ConfigError, match=r"data\.aux"):
        _build_transforms(
            base,
            catalog,
            {"image": ImageEncoder("img", root_dir=tmp_path), "roi": MaskInputEncoder("roi", root_dir=tmp_path)},
            {},
        )

    # Ambiguous mask across 2 image inputs fails fast
    two_images = {"left": ImageEncoder("left", root_dir=tmp_path), "right": ImageEncoder("right", root_dir=tmp_path)}
    ambiguous_mask = {"seg": MaskEncoder("seg", "mask", num_classes=2, root_dir=tmp_path)}
    with pytest.raises(ConfigError, match="requires explicit 'image_input'"):
        _build_transforms(base, catalog, two_images, ambiguous_mask)

    # Shared + independent AlbumentationsPipeline binding
    explicit_mask = {"seg": MaskEncoder("seg", "mask", num_classes=2, root_dir=tmp_path, image_input="left")}
    cfg_shared = base.model_copy(
        update={
            "transforms": base.transforms.model_validate(
                {
                    "train": {"_target_": "albumentations", "steps": [{"_target_": "HorizontalFlip", "p": 1.0}]},
                    "val": [
                        {
                            "_target_": "albumentations",
                            "inputs": ["left"],
                            "steps": [{"_target_": "Resize", "height": 4, "width": 4}],
                        },
                        {
                            "_target_": "albumentations",
                            "inputs": ["right"],
                            "steps": [{"_target_": "Resize", "height": 6, "width": 6}],
                        },
                    ],
                },
            ),
        },
    )
    bound = _build_transforms(cfg_shared, catalog, two_images, explicit_mask)
    shared = cast(AlbumentationsPipeline, bound[Stage.TRAIN][0])
    assert shared.inputs == ("left", "right")
    assert shared.masks == ("seg",)

    left_pipe, right_pipe = (cast(AlbumentationsPipeline, item) for item in bound[Stage.VAL])
    assert left_pipe.inputs == ("left",)
    assert left_pipe.masks == ("seg",)
    assert right_pipe.inputs == ("right",)
    assert right_pipe.masks == ()

    # Unknown pipeline input fails fast at build time
    cfg_bad = base.model_copy(
        update={
            "transforms": base.transforms.model_validate(
                {
                    "train": {
                        "_target_": "albumentations",
                        "inputs": ["missing"],
                        "steps": [{"_target_": "ToTensorV2"}],
                    },
                },
            ),
        },
    )
    with pytest.raises(ConfigError, match="unknown or non-image"):
        _build_transforms(
            cfg_bad,
            catalog,
            {"image": ImageEncoder("img")},
            {"y": LabelEncoder("y", "label", classes=["a", "b"])},
        )
