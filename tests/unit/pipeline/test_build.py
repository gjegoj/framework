"""Tests for experiment assembly."""

import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torch import Tensor, nn

from mlfw.config import (
    ComponentConfig,
    ExperimentConfig,
    HeadConfig,
    MetricConfig,
    ModelConfig,
    SchedulerConfig,
    TaskConfig,
    validate_experiment_components,
)
from mlfw.core import (
    Category,
    ComponentCatalog,
    ConfigError,
    DataError,
    DataSource,
    Geometry,
    InputEncoder,
    InputInfo,
    Layout,
    Modality,
    ModelError,
    Stage,
    TargetEncoder,
    TargetInfo,
    TensorInfo,
)
from mlfw.data import LabelEncoder, TableDataset
from mlfw.models import Head, LinearHead, Model
from mlfw.pipeline import bootstrap, load_builtin_packages, run_experiment, validate_experiment
from mlfw.pipeline.build import build_experiment, build_export, build_test
from mlfw.tasks import ClassificationTask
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


class _TinyModel(Model):
    @property
    def feature_info(self) -> dict[str, TensorInfo]:
        return {"pooled": TensorInfo(Layout.GLOBAL, 1)}

    def extract_features(self, inputs: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        return {"pooled": next(iter(inputs.values()))}


class _BackboneTinyModel(_TinyModel):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Linear(1, 1)

    def extract_features(self, inputs: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        return {"pooled": self.encoder(next(iter(inputs.values())))}


@pytest.mark.parametrize("assemble", [build_experiment, build_export])
@pytest.mark.parametrize(
    ("target", "missing"),
    [("onnx", "onnx"), ("mnn", "MNN"), ("tensorrt", "tensorrt")],
)
def test_export_runtime_is_checked_before_data_loading(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    assemble: Callable[[ExperimentConfig], object],
    target: str,
    missing: str,
) -> None:
    config = make_config(tmp_path)
    config.export["portable"] = ComponentConfig(target=target)
    (tmp_path / "data.csv").unlink()
    monkeypatch.setitem(sys.modules, missing, None)
    validate_experiment(config)  # Declaration validation remains usable without optional runtimes.
    with pytest.raises(ConfigError, match=rf"export\.portable: .*mlfw\[{target}\]"):
        assemble(config)


def test_onnx_runtime_dependency_is_only_required_for_verification(monkeypatch: pytest.MonkeyPatch) -> None:
    from mlfw.export import OnnxExporter

    for name in ("onnx", "onnxscript"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    with pytest.raises(ConfigError, match=r"mlfw\[onnx\]"):
        OnnxExporter().check_runtime()
    OnnxExporter(verify=False).check_runtime()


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
            "run": {"name": "test", "output_dir": tmp_path / "run"},
            "data": {
                "source": {"_target_": "table", "path": csv_path},
                "split": {"_target_": "random", "val_size": 0.25, "seed": 0},
                "inputs": {"features": {"_target_": f"{__name__}._VectorEncoder", "column": "feature"}},
                "loader": {"batch_size": 4, "num_workers": 0},
            },
            "model": {"_target_": f"{__name__}._TinyModel"},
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
    head = cast(Model, built.training_module.model).heads["label"]
    assert isinstance(head, LinearHead)
    assert isinstance(head.fc, nn.Linear)
    assert (head.fc.in_features, head.fc.out_features) == (1, 2)
    metric_ids = {id(built.training_module.metrics[stage]["label"][None]["accuracy"]) for stage in Stage}
    assert len(metric_ids) == 3

    optimizer_config = built.training_module.configure_optimizers()
    optimizer = optimizer_config["optimizer"]
    lr_scheduler = optimizer_config["lr_scheduler"]
    assert lr_scheduler["scheduler"].optimizer is optimizer
    assert lr_scheduler["interval"] == "epoch"
    assert "monitor" not in lr_scheduler
    optimized_parameters = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
    assert optimized_parameters == {id(parameter) for parameter in built.training_module.parameters()}


def test_explicit_arcface_and_default_initialize_the_same_prototypes_and_head(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    task = TaskConfig.model_validate(
        {
            "_target_": "metric_learning",
            "embedding_dim": 4,
            "target_encoder": config.tasks["label"].target_encoder,
        }
    )
    config.tasks["label"] = task
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        default = build_experiment(config).training_module.state_dict()
        task.loss = ComponentConfig.model_validate({"_target_": "arcface"})
        torch.manual_seed(7)
        explicit = build_experiment(config).training_module.state_dict()

    for key in ("tasks.label.loss.prototypes", "model.heads.label.fc.weight", "model.heads.label.fc.bias"):
        torch.testing.assert_close(explicit[key], default[key], rtol=0, atol=0)


@pytest.mark.parametrize("unsupported", ["tracking", "export"])
def test_build_rejects_unsupported_features_before_fitting(tmp_path: Path, unsupported: str) -> None:
    config = make_config(tmp_path)
    if unsupported == "tracking":
        config.tracking["backend"] = config.training.optimizer
        match = "tracking"
    else:
        config.export["onnx"] = config.training.optimizer
        match = "export"

    with pytest.raises(ConfigError, match=match):
        build_experiment(config)


@pytest.mark.parametrize("precision", ["16-true", "bf16-true", "64-true", "64", 64])
def test_build_rejects_unsupported_true_precision_modes(tmp_path: Path, precision: str | int) -> None:
    config = make_config(tmp_path)
    config.training = config.training.model_validate({**config.training.model_dump(), "precision": precision})
    with pytest.raises(ConfigError, match=r"training\.precision"):
        build_experiment(config)


def test_build_does_not_populate_an_explicit_empty_catalog(tmp_path: Path) -> None:
    catalog = ComponentCatalog()
    with pytest.raises(ConfigError, match=r"data.source.*table"):
        build_experiment(make_config(tmp_path), catalog=catalog)
    assert catalog.categories() == []
    assert catalog.type_coercers() == {}


def _unweighted_task(target_info: TargetInfo) -> ClassificationTask:
    return ClassificationTask(target_info)


def _weighted_task(target_info: TargetInfo, *, weight: float) -> ClassificationTask:
    return ClassificationTask(target_info, weight=weight)


@pytest.mark.parametrize(
    ("factory", "weight"),
    [
        ("mlfw.tasks.ClassificationTask", 0.75),
        (f"{__name__}._unweighted_task", 1.0),
        (f"{__name__}._weighted_task", 0.75),
    ],
)
def test_dotted_components_use_pipeline_arguments_even_with_an_empty_catalog(
    tmp_path: Path, factory: str, weight: float
) -> None:
    catalog = ComponentCatalog()
    config = make_config(tmp_path)
    config.data.source.target = "mlfw.data.TableSource"
    config.data.split = ComponentConfig(target="mlfw.data.RandomSplit", val_size=0.25)
    config.model.projection = ComponentConfig(target="mlfw.models.LinearHead", out_features=4)
    task = config.tasks["label"]
    task.target = factory
    task.weight = weight
    assert task.target_encoder is not None
    task.target_encoder.target = "mlfw.data.LabelEncoder"
    task.head = HeadConfig(target="mlfw.models.LinearHead", in_features=4)
    task.metrics = {}
    config.training.optimizer.target = "torch.optim.SGD"
    assert config.training.scheduler is not None
    config.training.scheduler.target = "torch.optim.lr_scheduler.StepLR"

    built = build_experiment(config, catalog=catalog)
    module = built.training_module
    assert module.tasks["label"].weight == weight
    assert module.model(built.data.example_inputs()).outputs["label"].shape == (1, 2)
    optimization = module.configure_optimizers()
    assert isinstance(optimization["optimizer"], torch.optim.SGD)
    assert isinstance(optimization["lr_scheduler"]["scheduler"], torch.optim.lr_scheduler.StepLR)
    assert catalog.categories() == []
    assert catalog.type_coercers() == {}


def test_validation_rejects_factories_that_cannot_receive_framework_arguments(tmp_path: Path) -> None:
    catalog = load_builtin_packages(ComponentCatalog())

    @catalog.registry(Category.HEADS).register("fixed")
    def fixed(in_features: int) -> LinearHead:
        return LinearHead(in_features, 2)

    @catalog.registry(Category.TARGETS).register("unnamed")
    def unnamed(column: str, classes: list[str]) -> LabelEncoder:
        return LabelEncoder(name="label", column=column, classes=classes)

    @catalog.registry(Category.OPTIMIZERS).register("custom")
    def custom(parameters: list[nn.Parameter], lr: float) -> torch.optim.SGD:
        return torch.optim.SGD(parameters, lr=lr)

    config = make_config(tmp_path)
    config.tasks["label"].head = HeadConfig(target="fixed")
    with pytest.raises(ConfigError, match=r"tasks\.label\.head.*fixed.*out_features.*framework"):
        validate_experiment(config, catalog=catalog)

    config = make_config(tmp_path)
    encoder = config.tasks["label"].target_encoder
    assert encoder is not None
    encoder.target = "unnamed"
    with pytest.raises(ConfigError, match=r"tasks\.label\.target_encoder.*unnamed.*name.*framework"):
        validate_experiment(config, catalog=catalog)

    config = make_config(tmp_path)
    config.training.optimizer.target = "custom"
    with pytest.raises(ConfigError, match=r"training\.optimizer.*custom.*params.*framework"):
        validate_experiment(config, catalog=catalog)


def test_head_can_forward_framework_arguments(tmp_path: Path) -> None:
    catalog = load_builtin_packages(ComponentCatalog())

    @catalog.registry(Category.HEADS).register("forwarding")
    def forwarding(**kwargs: int) -> LinearHead:
        return LinearHead(kwargs["in_features"], kwargs["out_features"])

    config = make_config(tmp_path)
    config.tasks["label"].head = HeadConfig(target="forwarding", in_features=1)
    built = build_experiment(config, catalog=catalog)
    assert built.training_module.model(built.data.example_inputs()).outputs["label"].shape == (1, 2)


@pytest.mark.parametrize("section", ["model.projection", "tasks.label.head"])
def test_reserved_dimensions_are_rejected_before_data_loading(tmp_path: Path, section: str) -> None:
    config = make_config(tmp_path)
    config.data.source = ComponentConfig(target="table", path="missing.csv")
    if section == "model.projection":
        config.model.projection = ComponentConfig(target="linear", in_features=1, out_features=4)
        key = "in_features"
    else:
        config.tasks["label"].head = HeadConfig(target="linear", out_features=2)
        key = "out_features"
    with pytest.raises(ConfigError) as error:
        build_experiment(config)
    assert f"{section}.{key}" in str(error.value)


def test_metric_accepts_matching_class_count_and_reports_conflict_at_its_path(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    metrics = config.tasks["label"].metrics
    metrics["accuracy"] = MetricConfig(target="MulticlassAccuracy", num_classes=2)
    built = build_experiment(config)
    metric = built.training_module.metrics[Stage.TRAIN]["label"][None]["accuracy"]
    assert metric.num_classes == 2
    metrics["accuracy"] = MetricConfig(target="MulticlassAccuracy", num_classes=3)
    with pytest.raises(ConfigError, match=r"tasks\.label\.metrics\.accuracy\.num_classes.*3.*2"):
        build_experiment(config)


def test_invalid_metric_reports_its_declaration_and_constructor_error(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    config.tasks["label"].metrics["top3"] = MetricConfig(target="MulticlassAccuracy", top_k=3)
    with pytest.raises(ConfigError, match=r"tasks\.label\.metrics\.top3.*MulticlassAccuracy.*top_k"):
        build_experiment(config)


def test_dotted_targets_do_not_add_categories_to_a_local_catalog(tmp_path: Path) -> None:
    catalog = ComponentCatalog()
    catalog.registry(Category.TARGETS, injected_params="name").register("label")(LabelEncoder)
    catalog.registry(Category.TASKS, injected_params="target_info").register("classification")(ClassificationTask)
    catalog.registry(Category.OPTIMIZERS, injected_params="params").register("SGD")(torch.optim.SGD)
    categories = catalog.categories()
    config = make_config(tmp_path)
    config.data.source.target = "mlfw.data.TableSource"
    config.data.split = ComponentConfig(target="mlfw.data.RandomSplit", val_size=0.25)
    config.tasks["label"].metrics = {}
    config.training.scheduler = None

    build_experiment(config, catalog=catalog)

    assert catalog.categories() == categories


def test_adamw_keeps_float_learning_rate_for_foreach_step(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    config.training.optimizer = ComponentConfig(target="AdamW", lr=0.1, foreach=True, weight_decay=0.0)
    config.training.scheduler = None
    optimizer = build_experiment(config).training_module.configure_optimizers()
    assert isinstance(optimizer, torch.optim.AdamW)
    parameter = optimizer.param_groups[0]["params"][0]
    before = parameter.detach().clone()
    parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    torch.testing.assert_close(parameter, before - 0.1)


def test_build_preserves_local_tensor_conversion(tmp_path: Path) -> None:
    catalog = load_builtin_packages(ComponentCatalog())
    catalog.register_type_coercer(Tensor, lambda value: torch.as_tensor(value, dtype=torch.float64))
    config = make_config(tmp_path)
    config.tasks["label"].loss = ComponentConfig(target="cross_entropy", weight=[1.0, 2.0])
    built = build_experiment(config, catalog=catalog)
    loss = built.training_module.tasks["label"].loss
    assert isinstance(loss, nn.CrossEntropyLoss)
    torch.testing.assert_close(loss.weight, torch.tensor([1.0, 2.0], dtype=torch.float64))


def test_later_build_does_not_change_an_existing_optimizer_factory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog = load_builtin_packages(ComponentCatalog())
    config = make_config(tmp_path)
    module = build_experiment(config, catalog=catalog).training_module
    assert module.optimizer_factory is not None
    assert isinstance(module.optimizer_factory(module.parameters()), torch.optim.SGD)

    process_catalog = load_builtin_packages(ComponentCatalog())
    monkeypatch.setattr(bootstrap, "CATALOG", process_catalog)
    process_catalog.registry(Category.OPTIMIZERS).register("SGD")(torch.optim.AdamW)
    second = build_experiment(config, catalog=catalog).training_module
    assert second.optimizer_factory is not None
    assert isinstance(module.optimizer_factory(module.parameters()), torch.optim.SGD)
    assert isinstance(second.optimizer_factory(second.parameters()), torch.optim.SGD)


def test_new_loss_kwargs_argument_needs_a_declaration_and_a_value(tmp_path: Path) -> None:
    class SpeciesTask(ClassificationTask):
        def loss_kwargs(self) -> dict[str, Any]:
            return {**super().loss_kwargs(), "class_names": self.target_info.classes}

    def species_loss(class_names: tuple[str, ...]) -> nn.Module:
        weights = {"negative": 1.0, "positive": 3.0}
        return nn.CrossEntropyLoss(weight=torch.tensor([weights[name] for name in class_names]))

    catalog = load_builtin_packages(ComponentCatalog())
    catalog.registry(Category.TASKS).register("species")(SpeciesTask)
    losses = catalog.registry(Category.LOSSES)
    losses.register("species_loss")(species_loss)
    config = make_config(tmp_path)
    task = config.tasks["label"]
    task.target = "species"
    task.loss = ComponentConfig(target="species_loss")
    with pytest.raises(ConfigError, match=r"tasks.label.loss.*class_names"):
        validate_experiment_components(config, catalog)

    losses.add_injected_params("class_names")
    built = build_experiment(config, catalog=catalog)
    loss = built.training_module.tasks["label"].loss
    assert isinstance(loss, nn.CrossEntropyLoss)
    torch.testing.assert_close(loss.weight, torch.tensor([1.0, 3.0]))

    task.target = "classification"
    validate_experiment_components(config, catalog)
    with pytest.raises(ConfigError, match=r"tasks.label.loss.*class_names"):
        build_experiment(config, catalog=catalog)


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
            "run": {"name": "test-seed", "seed": 7, "output_dir": tmp_path / "run"},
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
            "model": {"_target_": f"{__name__}._TinyModel"},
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

    isolated = load_builtin_packages(ComponentCatalog())
    built = build_experiment(config, catalog=isolated)

    train_dataset = built.data.train_dataloader().dataset
    assert isinstance(train_dataset, TableDataset)
    train_pipeline = train_dataset.transforms[0]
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
            "run": {"name": "test-seed", "seed": 7, "output_dir": tmp_path / "run"},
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
                "train": {
                    "_target_": "albumentations",
                    "steps": [{"_target_": "Normalize"}, {"_target_": "ToTensorV2"}],
                },
                "val": {
                    "_target_": "albumentations",
                    "steps": [{"_target_": "Normalize"}, {"_target_": "ToTensorV2"}],
                },
            },
            "model": {"_target_": f"{__name__}._TinyModel"},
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
    train_pipeline = train_dataset.transforms[0]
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


class _PixelModel(Model):
    @property
    def feature_info(self) -> dict[str, TensorInfo]:
        return {"decoder": TensorInfo(Layout.SPATIAL, 3)}

    def extract_features(self, inputs: Mapping[str, Any]) -> dict[str, Tensor]:
        return {"decoder": inputs["image"].float()}


class _InlineMask(TargetEncoder):
    def __init__(self, name: str) -> None:
        self.name = name

    def fit(self, train_frame: pd.DataFrame) -> TargetInfo:
        return TargetInfo(self.name, classes=("bg", "fg"), geometry=Geometry.MASK)

    def load(self, row: Mapping[str, Any]) -> np.ndarray[Any, Any]:
        return np.array([[1, 0, 0], [1, 0, 0]], dtype=np.uint8)

    def encode(self, value: Any) -> Tensor:
        return torch.as_tensor(value, dtype=torch.long)


def _mask_config(tmp_path: Path) -> ExperimentConfig:
    pixels = np.array([[255, 0, 0], [255, 0, 0]], dtype=np.uint8)
    Image.fromarray(pixels).save(tmp_path / "photo.png")
    path = tmp_path / "rows.csv"
    path.write_text("img\nphoto.png\n")
    return ExperimentConfig.model_validate(
        {
            "run": {"name": "inline-mask"},
            "data": {
                "source": {"_target_": "table", "path": {"train": path}},
                "inputs": {"image": {"_target_": "image", "column": "img", "root_dir": tmp_path}},
                "loader": {"batch_size": 1, "num_workers": 0},
            },
            "transforms": {
                "train": {
                    "_target_": "albumentations",
                    "steps": [{"_target_": "HorizontalFlip", "p": 1.0}, {"_target_": "ToTensorV2"}],
                },
            },
            "model": {"_target_": f"{__name__}._PixelModel"},
            "tasks": {
                "seg": {
                    "_target_": "segmentation",
                    "target_encoder": {"_target_": f"{__name__}._InlineMask"},
                    "head": {"_target_": "conv"},
                }
            },
            "training": {"optimizer": {"_target_": "SGD", "lr": 0.1}},
        }
    )


def test_build_uses_fitted_target_geometry_for_custom_masks(tmp_path: Path) -> None:
    batch = next(iter(build_experiment(_mask_config(tmp_path)).data.train_dataloader()))
    assert batch.inputs["image"][0, 0].tolist() == [[0, 0, 255], [0, 0, 255]]
    assert batch.targets["seg"][0].tolist() == [[0, 0, 1], [0, 0, 1]]


def test_segmentation_metrics_must_honor_ignored_background(tmp_path: Path) -> None:
    config = _mask_config(tmp_path)
    task = config.tasks["seg"]
    task.target_encoder = ComponentConfig(target="mask", column="img", classes=["bg", "fg"], ignore_index=0)
    task.metrics = {
        "iou": MetricConfig(target="MulticlassJaccardIndex", average="micro"),
        "explicit": MetricConfig(target="MulticlassJaccardIndex", average="micro", ignore_index=0),
    }
    collection = build_experiment(config).training_module.metrics[Stage.VAL]["seg"][None]
    collection.update(torch.ones(1, 2, 2, dtype=torch.long), torch.tensor([[[0, 1], [1, 1]]]))
    assert collection.compute() == {"iou": 1.0, "explicit": 1.0}

    task.metrics = {"dice": MetricConfig(target="DiceScore", input_format="mixed")}
    with pytest.raises(ConfigError, match=r"tasks\.seg\.metrics\.dice.*DiceScore.*ignore_index"):
        build_experiment(config)

    task.target_encoder = ComponentConfig(target=f"{__name__}._InlineMask")
    dice = build_experiment(config).training_module.metrics[Stage.VAL]["seg"][None]["dice"]
    dice.update(torch.tensor([[[[1.0, 0.0]], [[0.0, 1.0]]]]), torch.tensor([[[0, 1]]]))
    assert dice.compute().item() == 1.0


class VectorModel(Model):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Linear(1, 4)
        self.calls = 0

    @property
    def feature_info(self) -> dict[str, TensorInfo]:
        return {"pooled": TensorInfo(Layout.GLOBAL, 4)}

    def extract_features(self, inputs: Mapping[str, Any]) -> dict[str, Tensor]:
        self.calls += 1
        return {"pooled": self.encoder(inputs["features"])}


def routed_config(tmp_path: Path) -> ExperimentConfig:
    config = make_config(tmp_path)
    config.model = ModelConfig(target=f"{__name__}.VectorModel", features={"early": "encoder"})
    config.tasks["label"].head = HeadConfig(target="linear", source="early")
    return config


def test_probe_sizes_two_heads_once_and_restores_mode(tmp_path: Path) -> None:
    config = routed_config(tmp_path)
    config.tasks["second"] = config.tasks["label"].model_copy(deep=True)
    model = build_experiment(config).training_module.model
    assert isinstance(model, VectorModel)
    assert model.calls == 1
    assert model.training and model.encoder.training
    output = model({"features": torch.ones(3, 1)})
    assert output.outputs["second"].shape == (3, 2)
    assert output.outputs["label"].shape == (3, 2)
    assert model.calls == 2


def test_explicit_width_skips_probe_and_names_mismatched_source(tmp_path: Path) -> None:
    config = routed_config(tmp_path)
    assert config.tasks["label"].head is not None
    config.tasks["label"].head.in_features = 3
    model = build_experiment(config).training_module.model
    assert isinstance(model, VectorModel)
    assert model.calls == 0
    with pytest.raises(ModelError, match=r"label.*early"):
        model({"features": torch.ones(3, 1)})


def test_default_head_reports_the_inferred_width_and_source(tmp_path: Path) -> None:
    model = build_experiment(make_config(tmp_path)).training_module.model
    with pytest.raises(ModelError, match=r"Head 'label' source 'embedding' expected 1 channels, got 3"):
        model({"features": torch.ones(4, 3)})


def test_unknown_head_source_lists_feature_names_and_aliases(tmp_path: Path) -> None:
    config = routed_config(tmp_path)
    config.tasks["label"].head = HeadConfig(target="linear", source="embeddingg")
    with pytest.raises(ConfigError) as error:
        build_experiment(config)
    assert str(error.value) == (
        "Task 'label' reads unknown feature 'embeddingg'. Available: ['early', 'embedding', 'pooled']."
    )


def test_projection_and_its_published_hidden_layer_are_on_the_prediction_path(tmp_path: Path) -> None:
    config = routed_config(tmp_path)
    config.model.projection = ComponentConfig(target="mlp", out_features=2, hidden_features=[3])
    config.model.features = {"teacher_target": "projection.fc1"}
    config.tasks["label"].head = None
    model = build_experiment(config).training_module.model
    output = model({"features": torch.ones(3, 1)})
    assert output.features["teacher_target"].shape == (3, 3)
    assert output.features["embedding"].shape == (3, 2)
    output.outputs["label"].sum().backward()
    assert model.get_parameter("projection.fc1.weight").grad is not None


def test_image_input_is_explicit_only_when_ambiguous(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    config.model = ModelConfig(target="timm", model_name="resnet18", pretrained=False)
    for name in ("left", "right"):
        config.data.inputs[name] = ComponentConfig(target="image", column="feature")
    with pytest.raises(ConfigError, match=r"model\.inputs.*left.*right"):
        build_experiment(config)
    config.model.inputs = "right"
    model = build_experiment(config).training_module.model.eval()
    with torch.no_grad():
        output = model({"left": "unselected", "right": torch.randn(1, 3, 32, 32)})
    assert output.outputs["label"].shape == (1, 2)


def test_mobilenet_student_uses_one_projected_embedding_for_ce_and_mse(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    config.data.inputs = {"photo": ComponentConfig(target="image", column="feature")}
    config.model = ModelConfig(
        target="timm",
        model_name="mobilenetv3_small_100",
        pretrained=False,
        projection=ComponentConfig(target="linear", out_features=512),
    )
    model = build_experiment(config).training_module.model.eval()
    output = model({"photo": torch.randn(2, 3, 32, 32)})
    student = output.features["embedding"]
    head = model.get_submodule("heads.label")
    projection = model.get_submodule("projection")
    assert isinstance(projection, LinearHead) and projection.fc.weight.shape == (512, 1024)
    assert student.shape == (2, 512)
    torch.testing.assert_close(output.outputs["label"], head(student))
    mse = nn.functional.mse_loss(student, torch.ones_like(student))
    ce = nn.functional.cross_entropy(output.outputs["label"], torch.tensor([0, 1]))
    encoder_weight = model.get_parameter("encoder.conv_stem.weight")
    for loss in (mse, ce):
        gradients = torch.autograd.grad(loss, (projection.fc.weight, encoder_weight), retain_graph=True)
        assert all(gradient.abs().sum() > 0 for gradient in gradients)
    assert output.features["pooled"].shape == (2, 1024)


def test_build_rejects_projection_with_pooling(tmp_path: Path) -> None:
    config = routed_config(tmp_path)
    config.model.projection = ComponentConfig(target="mlp", out_features=2, hidden_features=[3], pooling="avg")
    config.tasks["label"].head = None
    with pytest.raises(ConfigError, match="pooling"):
        build_experiment(config)


def test_build_rejects_explicit_inputs_on_non_image_model(tmp_path: Path) -> None:
    config = routed_config(tmp_path)
    config.model.inputs = "features"
    with pytest.raises(ConfigError, match=r"model\.inputs"):
        build_experiment(config)


@pytest.mark.parametrize("first", ["missing_pool", "probed"])
def test_build_validates_shared_probed_alias_independent_of_task_order(tmp_path: Path, first: str) -> None:
    img_path = tmp_path / "img.png"
    Image.new("RGB", (32, 32), color=(10, 20, 30)).save(img_path)
    csv_path = tmp_path / "spatial.csv"
    pd.DataFrame({"img": ["img.png"] * 4, "label": ["a", "a", "b", "b"]}).to_csv(csv_path, index=False)

    missing_pool = {
        "_target_": "classification",
        "target_encoder": {"_target_": "label", "column": "label", "classes": ["a", "b"]},
        "head": {"_target_": "linear", "source": "early", "in_features": 128},
    }
    probed = {
        "_target_": "classification",
        "target_encoder": {"_target_": "label", "column": "label", "classes": ["a", "b"]},
        "head": {"_target_": "linear", "source": "early", "pooling": "avg"},
    }
    tasks = (
        {"missing_pool": missing_pool, "probed": probed}
        if first == "missing_pool"
        else {"probed": probed, "missing_pool": missing_pool}
    )
    config = ExperimentConfig.model_validate(
        {
            "run": {"name": "test", "output_dir": tmp_path / "run"},
            "data": {
                "source": {"_target_": "table", "path": csv_path},
                "split": {"_target_": "random", "val_size": 0.5, "seed": 0},
                "inputs": {"image": {"_target_": "image", "column": "img", "root_dir": tmp_path}},
                "loader": {"batch_size": 2, "num_workers": 0},
            },
            "transforms": {
                "train": {
                    "_target_": "albumentations",
                    "steps": [{"_target_": "Normalize"}, {"_target_": "ToTensorV2"}],
                },
                "val": {
                    "_target_": "albumentations",
                    "steps": [{"_target_": "Normalize"}, {"_target_": "ToTensorV2"}],
                },
            },
            "model": {
                "_target_": "timm",
                "model_name": "resnet18",
                "pretrained": False,
                "features": {"early": "encoder.layer2"},
            },
            "tasks": tasks,
            "training": {"optimizer": {"_target_": "SGD", "lr": 0.01}, "max_epochs": 1},
        },
    )
    with pytest.raises(ConfigError, match="pooling"):
        build_experiment(config)


class _TokenClsHead(LinearHead):
    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__(in_features, out_features)

    def forward(self, inputs: Tensor) -> Tensor:
        out: Tensor = self.fc(inputs[:, 0])
        return out


def test_build_allows_custom_head_on_vit_unpooled_with_explicit_width(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    config.data.inputs = {"photo": ComponentConfig(target="image", column="feature")}
    config.model = ModelConfig(target="timm", model_name="vit_tiny_patch16_224", pretrained=False)
    config.tasks["label"].head = HeadConfig(
        target=f"{__name__}._TokenClsHead",
        source="unpooled",
        in_features=192,
    )
    model = build_experiment(config).training_module.model.eval()
    with torch.no_grad():
        output = model({"photo": torch.randn(1, 3, 224, 224)})
    assert output.outputs["label"].shape == (1, 2)


def test_example_inputs_prefers_val_over_train() -> None:
    from torch.utils.data import Dataset

    from mlfw.core import DatasetInfo, Sample
    from mlfw.training import TrainingData

    class _MarkerDataset(Dataset[Sample]):
        def __init__(self, marker: float) -> None:
            self.marker = marker

        def __len__(self) -> int:
            return 1

        def __getitem__(self, idx: int) -> Sample:
            return Sample(inputs={"x": torch.tensor([self.marker])})

    info = DatasetInfo(inputs={}, targets={})
    with_val = TrainingData({Stage.TRAIN: _MarkerDataset(1.0), Stage.VAL: _MarkerDataset(2.0)}, info=info)
    torch.testing.assert_close(with_val.example_inputs()["x"], torch.tensor([[2.0]]))

    train_only = TrainingData({Stage.TRAIN: _MarkerDataset(1.0)}, info=info)
    torch.testing.assert_close(train_only.example_inputs()["x"], torch.tensor([[1.0]]))


def test_build_rejects_batch_transform_in_sample_section(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    config.transforms.train = ComponentConfig(target="MixUp", alpha=0.4)
    with pytest.raises(ConfigError, match="Split 'train': Batch transform 'MixUp' cannot run on individual samples"):
        build_experiment(config)


def test_build_uses_custom_catalog_type_coercers(tmp_path: Path) -> None:
    class _PathSource(DataSource):
        def __init__(self, location: Path) -> None:
            assert isinstance(location, Path)
            self.location = location.resolve()

        def load(self) -> pd.DataFrame:
            return pd.read_csv(self.location)

    csv_path = tmp_path / "data.csv"
    img_arr = torch.zeros((4, 4, 3), dtype=torch.uint8).numpy()
    img_arr[:, 0, :] = 255
    Image.fromarray(img_arr).save(tmp_path / "img.png")
    pd.DataFrame({"img": ["img.png"] * 4, "label": ["a", "b", "a", "b"]}).to_csv(csv_path, index=False)

    custom_catalog = load_builtin_packages(ComponentCatalog())
    custom_catalog.registry(Category.SOURCES).register("path_source")(_PathSource)
    custom_catalog.register_type_coercer(Path, Path)

    config = ExperimentConfig.model_validate(
        {
            "run": {"name": "coercer", "seed": 1, "output_dir": tmp_path / "out"},
            "data": {
                "source": {"_target_": "path_source", "location": str(csv_path)},
                "split": {"_target_": "random", "val_size": 0.5, "seed": 0},
                "inputs": {"image": {"_target_": "image", "column": "img", "root_dir": tmp_path}},
                "loader": {"batch_size": 2, "num_workers": 0},
            },
            "transforms": {
                "train": {
                    "_target_": "albumentations",
                    "seed": 1,
                    "steps": [{"_target_": "HorizontalFlip", "p": 0.5}, {"_target_": "ToTensorV2"}],
                },
                "val": {"_target_": "albumentations", "steps": [{"_target_": "ToTensorV2"}]},
            },
            "model": {"_target_": "timm", "model_name": "resnet18", "pretrained": False},
            "tasks": {
                "label": {
                    "_target_": "classification",
                    "target_encoder": {"_target_": "label", "column": "label", "classes": ["a", "b"]},
                },
            },
            "training": {"optimizer": {"_target_": "SGD", "lr": 0.01}, "max_epochs": 1},
        },
    )
    built = build_experiment(config, catalog=custom_catalog)
    assert built.data.dataset_info.targets["label"].num_classes == 2


def test_build_refuses_4d_hook_probing_on_nhwc_swin_backbone(tmp_path: Path) -> None:
    Image.new("RGB", (224, 224), color=(10, 20, 30)).save(tmp_path / "img.png")
    csv_path = tmp_path / "data.csv"
    pd.DataFrame({"img": ["img.png"] * 4, "label": ["a", "b", "a", "b"]}).to_csv(csv_path, index=False)
    config = ExperimentConfig.model_validate(
        {
            "run": {"name": "swin-hook", "seed": 0, "output_dir": tmp_path / "out"},
            "data": {
                "source": {"_target_": "table", "path": csv_path},
                "split": {"_target_": "random", "val_size": 0.5, "seed": 0},
                "inputs": {"image": {"_target_": "image", "column": "img", "root_dir": tmp_path}},
                "loader": {"batch_size": 2, "num_workers": 0},
            },
            "transforms": {
                "train": {
                    "_target_": "albumentations",
                    "steps": [{"_target_": "Normalize"}, {"_target_": "ToTensorV2"}],
                },
                "val": {
                    "_target_": "albumentations",
                    "steps": [{"_target_": "Normalize"}, {"_target_": "ToTensorV2"}],
                },
            },
            "model": {
                "_target_": "timm",
                "model_name": "swin_tiny_patch4_window7_224",
                "pretrained": False,
                "features": {"stage": "encoder.layers.3"},
            },
            "tasks": {
                "label": {
                    "_target_": "classification",
                    "target_encoder": {"_target_": "label", "column": "label", "classes": ["a", "b"]},
                    "head": {"_target_": "mlp", "source": "stage", "pooling": "avg", "hidden_features": [16]},
                },
            },
            "training": {"optimizer": {"_target_": "SGD", "lr": 0.01}, "max_epochs": 1},
        },
    )
    with pytest.raises(ConfigError, match="NHWC"):
        build_experiment(config)


def test_build_experiment_assembles_flat_composite_loss_with_task_loss_kwargs(tmp_path: Path) -> None:
    import cv2
    from segmentation_models_pytorch.losses import DiceLoss

    from mlfw.losses import CompositeLoss
    from mlfw.tasks import Task

    rows = []
    for idx in range(4):
        img_name = f"img_{idx}.png"
        mask_name = f"mask_{idx}.png"
        cv2.imwrite(str(tmp_path / img_name), np.full((32, 32, 3), idx * 40, dtype=np.uint8))
        mask = np.zeros((32, 32), dtype=np.uint8)
        mask[:, 16:] = 1
        mask[0, 0] = 255
        cv2.imwrite(str(tmp_path / mask_name), mask)
        rows.append(f"{img_name},{mask_name}")
    csv_path = tmp_path / "seg.csv"
    csv_path.write_text("img,mask\n" + "\n".join(rows) + "\n", encoding="utf-8")

    config = ExperimentConfig.model_validate(
        {
            "run": {"name": "seg-composite", "seed": 0, "output_dir": tmp_path / "out"},
            "data": {
                "source": {"_target_": "table", "path": csv_path},
                "split": {"_target_": "random", "val_size": 0.5, "seed": 0},
                "inputs": {"image": {"_target_": "image", "column": "img", "root_dir": tmp_path}},
                "loader": {"batch_size": 2, "num_workers": 0},
            },
            "transforms": {
                "train": {
                    "_target_": "albumentations",
                    "steps": [{"_target_": "Normalize"}, {"_target_": "ToTensorV2"}],
                },
                "val": {
                    "_target_": "albumentations",
                    "steps": [{"_target_": "Normalize"}, {"_target_": "ToTensorV2"}],
                },
            },
            "model": {"_target_": "smp", "arch": "Unet", "encoder_name": "resnet18", "encoder_weights": None},
            "tasks": {
                "mask": {
                    "_target_": "segmentation",
                    "target_encoder": {
                        "_target_": "mask",
                        "column": "mask",
                        "root_dir": tmp_path,
                        "classes": ["bg", "fg"],
                        "ignore_index": 255,
                    },
                    "loss": {
                        "_target_": "composite",
                        "losses": {
                            "ce": {"_target_": "CrossEntropyLoss"},
                            "dice": {"_target_": "dice"},
                        },
                        "weights": {"ce": 0.4, "dice": 0.6},
                    },
                },
            },
            "training": {"optimizer": {"_target_": "SGD", "lr": 0.01}, "max_epochs": 1},
        },
    )
    built = build_experiment(config)
    seg_task = built.training_module.tasks["mask"]
    assert isinstance(seg_task, Task)
    assert isinstance(seg_task.loss, CompositeLoss)
    assert seg_task.loss.weights == {"ce": 0.4, "dice": 0.6}
    assert isinstance(seg_task.loss.losses["ce"], nn.CrossEntropyLoss)
    assert seg_task.loss.losses["ce"].ignore_index == 255
    assert isinstance(seg_task.loss.losses["dice"], DiceLoss)
    assert seg_task.loss.losses["dice"].mode == "multiclass"
    assert seg_task.loss.losses["dice"].ignore_index == 255

    # 2-pixel mask proves ignore_index=255 reaches both children inside CompositeLoss.
    logits = torch.zeros((1, 2, 1, 2), requires_grad=True)
    pix_mask = torch.tensor([[[1, 255]]])
    pix_loss = seg_task.apply_loss(logits, pix_mask).loss
    pix_loss.backward()
    assert logits.grad is not None
    assert not torch.equal(logits.grad[0, :, 0, 0], torch.zeros(2))
    assert torch.equal(logits.grad[0, :, 0, 1], torch.zeros(2))

    batch = next(iter(built.data.train_dataloader()))
    loss = built.training_module.training_step(batch, 0)
    assert torch.isfinite(loss)
    loss.backward()


def test_validate_head_loss_pairs_supports_custom_cosine_head_composite_path_and_wrapper_loss() -> None:
    from mlfw.losses import CompositeLoss, CosineArcFaceLoss
    from mlfw.models import Head, LinearHead
    from mlfw.pipeline.tasks import validate_head_loss_pairs
    from mlfw.tasks import ClassificationTask

    class _CustomCosineHead(Head):
        outputs_cosines = True

        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            return inputs

    class _WrapperLoss(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.inner = CosineArcFaceLoss()

        def forward(self, outputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            out: torch.Tensor = self.inner(torch.nn.functional.normalize(outputs, dim=1), targets)
            return out

    class _StubModel(nn.Module):
        def __init__(self, head: Head) -> None:
            super().__init__()
            self.heads = nn.ModuleDict({"identity": head})

    info = TargetInfo(name="identity", classes=("a", "b", "c"))

    # 1. Custom head declaring outputs_cosines=True passes with CosineArcFaceLoss.
    task_cosine = ClassificationTask(info)
    task_cosine.set_loss(CosineArcFaceLoss())
    validate_head_loss_pairs(_StubModel(_CustomCosineHead()), {"identity": task_cosine})  # type: ignore[arg-type]

    # 2. LinearHead + CosineArcFaceLoss inside CompositeLoss reports exact path tasks.identity.loss.losses.margin.
    composite = CompositeLoss(losses={"ce": nn.CrossEntropyLoss(), "margin": CosineArcFaceLoss()})
    task_comp = ClassificationTask(info)
    task_comp.set_loss(composite)
    with pytest.raises(ConfigError, match=r"tasks\.identity\.loss\.losses\.margin"):
        validate_head_loss_pairs(_StubModel(LinearHead(4, 3)), {"identity": task_comp})  # type: ignore[arg-type]

    # 3. Custom wrapper loss that computes cosines internally passes with ordinary LinearHead.
    task_wrap = ClassificationTask(info)
    task_wrap.set_loss(_WrapperLoss())
    validate_head_loss_pairs(_StubModel(LinearHead(4, 3)), {"identity": task_wrap})  # type: ignore[arg-type]


def test_build_validates_binned_regression_bin_centers_and_metric_views(tmp_path: Path) -> None:
    csv_path = tmp_path / "binned.csv"
    pd.DataFrame({"feature": [0.1, 0.2, 0.3, 0.4] * 2, "age": [10.0, 30.0, 60.0, 90.0] * 2}).to_csv(
        csv_path,
        index=False,
    )
    base_raw: dict[str, Any] = {
        "run": {"name": "binned-test", "output_dir": tmp_path / "run"},
        "data": {
            "source": {"_target_": "table", "path": csv_path},
            "split": {"_target_": "random", "val_size": 0.25, "seed": 0},
            "inputs": {"features": {"_target_": f"{__name__}._VectorEncoder", "column": "feature"}},
            "loader": {"batch_size": 4, "num_workers": 0},
        },
        "model": {"_target_": f"{__name__}._TinyModel"},
        "tasks": {
            "age": {
                "_target_": "binned_regression",
                "num_bins": 3,
                "target_encoder": {"_target_": "continuous", "column": "age", "value_range": [0.0, 100.0]},
                "loss": {"_target_": "two_hot", "bin_centers": [0.0, 50.0, 100.0]},
                "metrics": {
                    "mae": {"_target_": "MeanAbsoluteError"},
                    "acc": {"_target_": "MulticlassAccuracy", "average": "micro", "view": "bins"},
                },
            },
        },
        "training": {"optimizer": {"_target_": "SGD", "lr": 0.05}, "max_epochs": 1},
    }

    built = build_experiment(ExperimentConfig.model_validate(base_raw))
    assert built.training_module.tasks["age"].state_dict() == {}

    from mlfw.losses import CompositeLoss, ExpectationLoss, HLGaussLoss

    comp_raw = {
        **base_raw,
        "tasks": {
            "age": {
                **base_raw["tasks"]["age"],
                "loss": {
                    "_target_": "composite",
                    "losses": {
                        "hl": {"_target_": "hl_gauss"},
                        "exp": {"_target_": "expectation", "distance": {"_target_": "l1"}},
                    },
                    "weights": {"exp": 0.2},
                },
            },
        },
    }
    comp_built = build_experiment(ExperimentConfig.model_validate(comp_raw))
    comp_loss = comp_built.training_module.tasks["age"].loss
    assert isinstance(comp_loss, CompositeLoss)
    assert isinstance(comp_loss.losses["hl"], HLGaussLoss)
    assert isinstance(comp_loss.losses["exp"], ExpectationLoss)
    assert isinstance(comp_loss.losses["exp"].distance, nn.L1Loss)
    assert comp_loss.weights == {"hl": 1.0, "exp": 0.2}

    bad_centers_raw = {
        **base_raw,
        "tasks": {
            "age": {
                **base_raw["tasks"]["age"],
                "loss": {"_target_": "two_hot", "bin_centers": [0.0, 1.0, 2.0]},
            },
        },
    }
    with pytest.raises(ConfigError, match="disagrees with task context"):
        build_experiment(ExperimentConfig.model_validate(bad_centers_raw))

    bad_view_raw = {
        **base_raw,
        "tasks": {
            "age": {
                **base_raw["tasks"]["age"],
                "loss": {"_target_": "two_hot"},
                "metrics": {"acc": {"_target_": "MulticlassAccuracy", "view": "nonexistent"}},
            },
        },
    }
    with pytest.raises(ConfigError, match="metric view"):
        build_experiment(ExperimentConfig.model_validate(bad_view_raw))


def test_native_plots_require_tracking_before_model_creation(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    config.tasks["label"].metrics["report"] = MetricConfig(target="ConfusionMatrix", task="multiclass")
    with pytest.raises(ConfigError, match=r"tasks\.label\.metrics\.report.*tracking"):
        build_experiment(config)


@pytest.mark.parametrize("thresholds", [3, 32])
@pytest.mark.parametrize("metric", ["MulticlassROC", "MulticlassPrecisionRecallCurve"])
def test_micro_mask_curves_reject_broken_threshold_grid(tmp_path: Path, metric: str, thresholds: int) -> None:
    config = _mask_config(tmp_path)
    config.tracking["team"] = ComponentConfig(target="clearml", project_name="test", task_name="masks")
    task = config.tasks["seg"]
    task.target_encoder = ComponentConfig(target="mask", column="img", classes=["bg", "a", "b"], ignore_index=255)
    task.metrics["curve"] = MetricConfig(target=metric, average="micro", thresholds=thresholds)
    with pytest.raises(ConfigError, match=r"tasks\.seg\.metrics\.curve.*micro.*thresholds.*macro"):
        build_experiment(config)


class _ZeroParamHead(Head):
    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, features: Tensor) -> Tensor:
        return features


class _CustomScheduler(torch.optim.lr_scheduler.LRScheduler):
    def __init__(self, optimizer: torch.optim.Optimizer, total_iters: int = 5, last_epoch: int = -1) -> None:
        self.total_iters = total_iters
        super().__init__(optimizer, last_epoch=last_epoch)

    def get_lr(self) -> list[float | Tensor]:
        return list(self.base_lrs)


def test_validate_experiment_derives_supported_schedulers_including_empty_catalog(tmp_path: Path) -> None:
    for scheduler_dict in (
        {"_target_": "OneCycleLR", "interval": "step"},
        {"_target_": "CosineAnnealingLR", "interval": "epoch"},
        {"_target_": "warmup_cosine", "interval": "step", "warmup_ratio": 0.1},
    ):
        config = make_config(tmp_path)
        config.training.scheduler = SchedulerConfig.model_validate(scheduler_dict)
        validate_experiment(config)

    # Dotted targets work identically with an empty ComponentCatalog.
    for dotted_scheduler in (
        {"_target_": "torch.optim.lr_scheduler.OneCycleLR", "interval": "step"},
        {"_target_": "torch.optim.lr_scheduler.CosineAnnealingLR", "interval": "epoch"},
        {"_target_": "mlfw.training.WarmupCosineLR", "interval": "epoch", "warmup_iters": 1},
    ):
        config = make_config(tmp_path)
        config.data.source.target = "mlfw.data.TableSource"
        config.data.split = ComponentConfig(target="mlfw.data.RandomSplit", val_size=0.25)
        config.tasks["label"].target = "mlfw.tasks.ClassificationTask"
        config.tasks["label"].metrics = {}
        assert config.tasks["label"].target_encoder is not None
        config.tasks["label"].target_encoder.target = "mlfw.data.LabelEncoder"
        config.training.optimizer.target = "torch.optim.SGD"
        config.training.scheduler = SchedulerConfig.model_validate(dotted_scheduler)
        validate_experiment(config, catalog=ComponentCatalog())


def test_validate_experiment_keeps_cyclic_step_and_custom_scheduler_contracts(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    config.training.scheduler = SchedulerConfig.model_validate({"_target_": "CyclicLR", "base_lr": 1e-4})
    with pytest.raises(ConfigError, match="max_lr"):
        validate_experiment(config)

    config.training.scheduler = SchedulerConfig.model_validate({"_target_": "StepLR"})
    with pytest.raises(ConfigError, match="step_size"):
        validate_experiment(config)

    # Custom scheduler defaults remain untouched.
    config.training.scheduler = SchedulerConfig.model_validate({"_target_": f"{__name__}._CustomScheduler"})
    built = build_experiment(config)
    configured = built.training_module.configure_optimizers()
    assert configured["lr_scheduler"]["scheduler"].total_iters == 5
    assert configured["lr_scheduler"]["name"] == "lr"
    assert configured["lr_scheduler"]["frequency"] == 1


@pytest.mark.parametrize(
    ("scheduler_dict", "task_lr", "extra_training", "match"),
    [
        ({"_target_": "ReduceLROnPlateau"}, None, {}, "nonblank 'monitor'"),
        ({"_target_": "ReduceLROnPlateau", "monitor": "   "}, None, {}, "nonblank 'monitor'"),
        ({"_target_": "ReduceLROnPlateau", "monitor": "val/loss", "interval": "step"}, None, {}, "interval: epoch"),
        (
            {"_target_": "ReduceLROnPlateau", "monitor": "val/loss"},
            None,
            {"limit_val_batches": 0},
            "validation is disabled",
        ),
        (
            {"_target_": "ReduceLROnPlateau", "monitor": "val/loss"},
            None,
            {"limit_val_batches": 0.0},
            "validation is disabled",
        ),
        (
            {"_target_": "ReduceLROnPlateau", "monitor": "val/loss", "frequency": 1},
            None,
            {"check_val_every_n_epoch": 2},
            "multiple of training.check_val_every_n_epoch=2",
        ),
        (
            {"_target_": "ReduceLROnPlateau", "monitor": "val/loss", "frequency": 3},
            None,
            {"check_val_every_n_epoch": 2},
            "multiple of training.check_val_every_n_epoch=2",
        ),
        ({"_target_": "StepLR", "step_size": 1, "monitor": "val/loss"}, None, {}, "does not support 'monitor'"),
        ({"_target_": "OneCycleLR", "interval": "epoch"}, None, {}, "interval: step"),
        (
            {"_target_": "OneCycleLR", "interval": "step", "epochs": 2},
            None,
            {},
            "total_steps, both epochs and steps_per_epoch",
        ),
        (
            {"_target_": "OneCycleLR", "interval": "step", "steps_per_epoch": 5},
            None,
            {},
            "total_steps, both epochs and steps_per_epoch",
        ),
        (
            {"_target_": "OneCycleLR", "interval": "step", "total_steps": 100, "epochs": 2, "steps_per_epoch": 5},
            None,
            {},
            "total_steps, both epochs and steps_per_epoch",
        ),
        (
            {"_target_": "OneCycleLR", "interval": "step", "max_lr": 0.1},
            0.2,
            {},
            r"training\.scheduler\.max_lr conflicts with tasks\.label\.lr",
        ),
        (
            {"_target_": "OneCycleLR", "interval": "step", "max_lr": [0.1, 0.2]},
            0.2,
            {},
            r"training\.scheduler\.max_lr conflicts with tasks\.label\.lr",
        ),
        (
            {"_target_": "CosineAnnealingLR", "interval": "epoch", "frequency": 2},
            None,
            {},
            "requires frequency=1",
        ),
        (
            {"_target_": "warmup_cosine", "interval": "epoch", "warmup_ratio": 0.1, "frequency": 2},
            None,
            {},
            "requires frequency=1",
        ),
    ],
)
def test_validate_experiment_rejects_invalid_scheduler_policies(
    tmp_path: Path,
    scheduler_dict: dict[str, Any],
    task_lr: float | None,
    extra_training: dict[str, Any],
    match: str,
) -> None:
    config = make_config(tmp_path)
    if extra_training:
        config.training = config.training.model_validate(
            {**config.training.model_dump(by_alias=True), **extra_training}
        )
    config.training.scheduler = SchedulerConfig.model_validate(scheduler_dict)
    config.tasks["label"].lr = task_lr
    with pytest.raises(ConfigError, match=match):
        validate_experiment(config)


def test_validate_experiment_accepts_valid_plateau_onecycle_and_explicit_cosine(tmp_path: Path) -> None:
    for extra_training, scheduler_dict in (
        ({"check_val_every_n_epoch": 2}, {"_target_": "ReduceLROnPlateau", "monitor": "val/loss", "frequency": 2}),
        ({"check_val_every_n_epoch": 2}, {"_target_": "ReduceLROnPlateau", "monitor": "val/loss", "frequency": 4}),
        ({"limit_val_batches": 0}, {"_target_": "ReduceLROnPlateau", "monitor": "train/loss", "frequency": 1}),
        ({}, {"_target_": "OneCycleLR", "interval": "step"}),
        ({}, {"_target_": "OneCycleLR", "interval": "step", "total_steps": 10}),
        ({}, {"_target_": "OneCycleLR", "interval": "step", "epochs": 2, "steps_per_epoch": 5}),
        ({}, {"_target_": "CosineAnnealingLR", "T_max": 4, "frequency": 2}),
    ):
        config = make_config(tmp_path)
        if extra_training:
            config.training = config.training.model_validate(
                {**config.training.model_dump(by_alias=True), **extra_training}
            )
        config.training.scheduler = SchedulerConfig.model_validate(scheduler_dict)
        validate_experiment(config)


def test_validate_experiment_rejects_lr_monitor_without_tracking(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    config.callbacks["lr"] = ComponentConfig(target="LearningRateMonitor")
    with pytest.raises(ConfigError, match=r"callbacks\.lr.*requires tracking"):
        validate_experiment(config)


def test_build_experiment_rejects_lr_monitor_factory_without_tracking_and_exposes_typed_refs(tmp_path: Path) -> None:
    from lightning.pytorch.callbacks import LearningRateMonitor

    catalog = load_builtin_packages(ComponentCatalog())

    @catalog.registry(Category.CALLBACKS).register("make_lr_monitor")
    def make_lr_monitor() -> LearningRateMonitor:
        return LearningRateMonitor()

    config = make_config(tmp_path)
    config.callbacks["lr"] = ComponentConfig(target="make_lr_monitor")
    validate_experiment(config, catalog=catalog)
    with pytest.raises(ConfigError, match=r"callbacks\.lr.*requires tracking"):
        build_experiment(config, catalog=catalog)

    clean = make_config(tmp_path)
    built = build_experiment(clean, catalog=catalog)
    assert built.model is built.training_module.model
    assert list(built.tasks) == ["label"]
    assert built.tasks["label"] is built.training_module.tasks["label"]


def test_build_fails_fast_on_zero_param_task_lr_and_wraps_optimizer_scheduler_errors(tmp_path: Path) -> None:
    # 0-param task with task.lr fails fast inside build_experiment while shared projection remains trainable
    config = make_config(tmp_path)
    config.model.projection = ComponentConfig(target="linear", out_features=2)
    config.tasks["label"].head = HeadConfig(target=f"{__name__}._ZeroParamHead")
    config.tasks["label"].lr = 0.01
    with pytest.raises(ConfigError, match=r"tasks\.label\.lr.*owns no parameters"):
        build_experiment(config)

    # Adagrad + OneCycleLR wraps raw ValueError as ConfigError
    opt_config = make_config(tmp_path)
    opt_config.training.optimizer = ComponentConfig(target="Adagrad", lr=0.01)
    opt_config.training.scheduler = SchedulerConfig(target="OneCycleLR", interval="step", total_steps=4)
    built = build_experiment(opt_config)
    with pytest.raises(ConfigError, match=r"training\.scheduler \(OneCycleLR\)"):
        built.training_module.configure_optimizers()

    # Negative optimizer lr wraps raw ValueError as ConfigError
    bad_opt = make_config(tmp_path)
    bad_opt.training.optimizer = ComponentConfig(target="SGD", lr=-0.1)
    built_bad = build_experiment(bad_opt)
    with pytest.raises(ConfigError, match=r"training\.optimizer \(SGD\)"):
        built_bad.training_module.configure_optimizers()


@pytest.mark.parametrize(
    "scheduler_dict",
    [
        {"_target_": "StepLR", "step_size": 2},
        {"_target_": "ReduceLROnPlateau", "monitor": "val/loss"},
        {"_target_": "CosineAnnealingLR", "T_max": 10},
    ],
)
def test_explicit_schedulers_configure_optimizers_without_attached_trainer(
    tmp_path: Path,
    scheduler_dict: dict[str, Any],
) -> None:
    from unittest.mock import PropertyMock, patch

    from mlfw.training import TrainingModule

    config = make_config(tmp_path)
    config.training.scheduler = SchedulerConfig.model_validate(scheduler_dict)
    built = build_experiment(config)
    with patch.object(TrainingModule, "trainer", new_callable=PropertyMock) as trainer_prop:
        configured = built.training_module.configure_optimizers()
        assert "scheduler" in configured["lr_scheduler"]
        trainer_prop.assert_not_called()


class _PassthroughBatchTransform:
    def __call__(self, batch: Any) -> Any:
        return batch


def _image_classification_config(tmp_path: Path, *, max_epochs: int = 10) -> ExperimentConfig:
    img_path = tmp_path / "img.png"
    Image.new("RGB", (8, 8), color=(10, 20, 30)).save(img_path)
    csv_path = tmp_path / "img.csv"
    pd.DataFrame({"img": ["img.png"] * 4, "label": ["a", "b", "a", "b"]}).to_csv(csv_path, index=False)
    return ExperimentConfig.model_validate(
        {
            "run": {"name": "batch-transform", "seed": 0, "output_dir": tmp_path / "out"},
            "data": {
                "source": {"_target_": "table", "path": csv_path},
                "split": {"_target_": "random", "val_size": 0.5, "seed": 0},
                "inputs": {"image": {"_target_": "image", "column": "img", "root_dir": tmp_path}},
                "loader": {"batch_size": 2, "num_workers": 0},
            },
            "transforms": {
                "train": {
                    "_target_": "albumentations",
                    "steps": [{"_target_": "Normalize"}, {"_target_": "ToTensorV2"}],
                },
                "val": {
                    "_target_": "albumentations",
                    "steps": [{"_target_": "Normalize"}, {"_target_": "ToTensorV2"}],
                },
            },
            "model": {
                "_target_": "timm",
                "model_name": "resnet18",
                "pretrained": False,
                "channels": [16, 32, 64, 128],
            },
            "tasks": {
                "label": {
                    "_target_": "classification",
                    "target_encoder": {"_target_": "label", "column": "label", "classes": ["a", "b"]},
                },
            },
            "training": {"optimizer": {"_target_": "SGD", "lr": 0.01}, "max_epochs": max_epochs},
        },
    )


def test_build_wires_transforms_batch_with_int_and_fraction_until(tmp_path: Path) -> None:
    from mlfw.config import BatchTransformConfig

    config = _image_classification_config(tmp_path, max_epochs=100)
    config.transforms.batch = BatchTransformConfig.model_validate(
        {
            "_target_": "BatchOneOf",
            "until": 0.28,
            "transforms": [
                {"_target_": "MixUp", "alpha": 0.4},
                {"_target_": "CutMix", "alpha": 1.0},
            ],
        },
    )
    built = build_experiment(config)
    assert built.data._batch_transform is not None
    # 0.28 * 100 in IEEE-754 is 28.000000000000004; rounding avoids jumping to 29.
    assert built.data._batch_transform_until_epoch == 28

    config.transforms.batch = BatchTransformConfig(target="MixUp", alpha=0.5, until=3)
    built_int = build_experiment(config)
    assert built_int.data._batch_transform_until_epoch == 3


def test_build_rejects_incompatible_transforms_batch_configurations(tmp_path: Path) -> None:
    from mlfw.config import BatchTransformConfig

    # Sample transforms rejected in transforms.batch.
    sample_cfg = _image_classification_config(tmp_path)
    sample_cfg.transforms.batch = BatchTransformConfig(
        target="albumentations",
        steps=[{"_target_": "HorizontalFlip", "p": 0.5}],
    )
    with pytest.raises(ConfigError, match=r"transforms\.batch.*sample transform"):
        build_experiment(sample_cfg)

    albu_cfg = _image_classification_config(tmp_path)
    albu_cfg.transforms.batch = BatchTransformConfig(target="HorizontalFlip", p=0.5)
    with pytest.raises(ConfigError, match=r"transforms\.batch.*sample transform"):
        build_experiment(albu_cfg)

    # Hard-target loss (CosineArcFaceLoss) rejected with target-mixing batch transform.
    arcface_cfg = _image_classification_config(tmp_path)
    arcface_cfg.tasks["label"].head = HeadConfig(target="cosine")
    arcface_cfg.tasks["label"].loss = ComponentConfig(target="cosine_arcface")
    arcface_cfg.transforms.batch = BatchTransformConfig(target="MixUp", alpha=0.4)
    with pytest.raises(ConfigError, match=r"transforms\.batch.*mixes targets.*CosineArcFaceLoss"):
        build_experiment(arcface_cfg)

    # Non-mixing custom batch transform is still allowed with CosineArcFaceLoss.
    arcface_cfg.transforms.batch = BatchTransformConfig(target=f"{__name__}._PassthroughBatchTransform")
    built_custom = build_experiment(arcface_cfg)
    assert isinstance(built_custom.data._batch_transform, _PassthroughBatchTransform)

    # Multi-view / grouped tasks reject transforms.batch.
    grouped_cfg = _image_classification_config(tmp_path)
    grouped_cfg.transforms.train = ComponentConfig(
        target="albumentations",
        views=2,
        steps=[{"_target_": "Normalize"}, {"_target_": "ToTensorV2"}],
    )
    grouped_cfg.transforms.val = ComponentConfig(
        target="albumentations",
        views=2,
        steps=[{"_target_": "Normalize"}, {"_target_": "ToTensorV2"}],
    )
    grouped_cfg.transforms.batch = BatchTransformConfig(target="MixUp", alpha=0.4)
    grouped_cfg.tasks = {
        "contrast": TaskConfig(
            target="contrastive",
            embedding_dim=4,
            loss=ComponentConfig(target="nt_xent", temperature=0.1),
        ),
    }
    with pytest.raises(ConfigError, match=r"transforms\.batch.*grouped or multi-view"):
        build_experiment(grouped_cfg)


def test_build_validates_callback_types_and_freeze_targets(tmp_path: Path) -> None:
    # Non-Callback object in callbacks is rejected.
    bad_cb = _image_classification_config(tmp_path)
    bad_cb.callbacks["not_a_cb"] = ComponentConfig(target=f"{__name__}._PassthroughBatchTransform")
    with pytest.raises(ConfigError, match=r"callbacks\.not_a_cb.*must build a lightning Callback"):
        build_experiment(bad_cb)

    # Unknown module path in Freeze fails fast before training.
    bad_path = _image_classification_config(tmp_path)
    bad_path.callbacks["freeze"] = ComponentConfig(target="freeze", modules="nonexistent")
    with pytest.raises(ConfigError, match=r"Freeze: unknown module or parameter path 'nonexistent'"):
        build_experiment(bad_path)

    # Overlapping Freeze callbacks fail fast (including parameter path inside a frozen module).
    overlap = _image_classification_config(tmp_path)
    overlap.callbacks["f1"] = ComponentConfig(target="freeze", modules="encoder", until=3)
    overlap.callbacks["f2"] = ComponentConfig(target="freeze", modules="encoder.layer1", until=1)
    with pytest.raises(ConfigError, match=r"callbacks\.f2 overlaps with callbacks\.f1"):
        build_experiment(overlap)

    param_overlap = _image_classification_config(tmp_path)
    param_overlap.callbacks["f1"] = ComponentConfig(target="freeze", modules="encoder", until=3)
    param_overlap.callbacks["f2"] = ComponentConfig(target="freeze", modules="encoder.conv1.weight", until=1)
    with pytest.raises(ConfigError, match=r"callbacks\.f2 overlaps with callbacks\.f1"):
        build_experiment(param_overlap)

    # Non-overlapping Freeze callbacks (progressive unfreezing) build cleanly.
    progressive = _image_classification_config(tmp_path)
    progressive.callbacks["freeze_early"] = ComponentConfig(target="freeze", modules="encoder.layer1", until=3)
    progressive.callbacks["freeze_late"] = ComponentConfig(target="freeze", modules="encoder.layer4", until=1)
    built = build_experiment(progressive)
    assert len(built.callbacks) == 2


def test_build_validates_ema_summary_and_progress_callbacks(tmp_path: Path) -> None:
    # EMA resolves cleanly, allows save_weights_only=True, and rejects duplicate weight averaging callbacks.
    ema_cfg = _image_classification_config(tmp_path)
    ema_cfg.callbacks["ema"] = ComponentConfig(target="ema", decay=0.99, after=0.5)
    ema_cfg.callbacks["ckpt"] = ComponentConfig(target="ModelCheckpoint", save_weights_only=True)
    built_ema = build_experiment(ema_cfg)
    assert len(built_ema.callbacks) == 2

    # Native Lightning EMAWeightAveraging + save_weights_only=True fails fast pointing to '_target_: ema'.
    native_ema_cfg = _image_classification_config(tmp_path)
    native_ema_cfg.callbacks["ema"] = ComponentConfig(target="EMAWeightAveraging", decay=0.99)
    native_ema_cfg.callbacks["ckpt"] = ComponentConfig(target="ModelCheckpoint", save_weights_only=True)
    with pytest.raises(ConfigError, match=r"callbacks\.ckpt.*save_weights_only=True.*_target_: ema"):
        build_experiment(native_ema_cfg)

    # Native Lightning EMAWeightAveraging + full checkpoint with a test split fails fast (reloads raw weights).
    native_full_cfg = _image_classification_config(tmp_path)
    native_full_cfg.data.split = ComponentConfig(target="random", val_size=0.25, test_size=0.25, seed=1)
    native_full_cfg.callbacks["ema"] = ComponentConfig(target="EMAWeightAveraging", decay=0.99)
    native_full_cfg.callbacks["ckpt"] = ComponentConfig(target="ModelCheckpoint", save_weights_only=False)
    with pytest.raises(ConfigError, match=r"overwrites loaded checkpoint weights.*_target_: ema"):
        build_experiment(native_full_cfg)

    ema_cfg.callbacks["ema2"] = ComponentConfig(target="EMAWeightAveraging", decay=0.99)
    with pytest.raises(ConfigError, match=r"callbacks\.ema2 conflicts with callbacks\.ema.*only one weight averaging"):
        build_experiment(ema_cfg)

    # TreeModelSummary resolves by short name, is ordered after Freeze regardless of YAML order, and rejects duplicates.
    summary_cfg = _image_classification_config(tmp_path)
    summary_cfg.callbacks["summary"] = ComponentConfig(target="model_summary", max_depth=2)
    summary_cfg.callbacks["freeze"] = ComponentConfig(target="freeze", modules="encoder", until=1)
    built_summary = build_experiment(summary_cfg)
    assert len(built_summary.callbacks) == 2
    assert type(built_summary.callbacks[0]).__name__ == "Freeze"
    assert type(built_summary.callbacks[1]).__name__ == "TreeModelSummary"

    summary_cfg.callbacks["summary2"] = ComponentConfig(target="RichModelSummary")
    with pytest.raises(ConfigError, match=r"callbacks\.summary2 conflicts with callbacks\.summary"):
        build_experiment(summary_cfg)

    # MetricsProgressBar resolves by short name and rejects duplicate or explicitly disabled progress bars.
    prog_cfg = _image_classification_config(tmp_path)
    prog_cfg.callbacks["progress"] = ComponentConfig(target="progress", metric_filters=["loss"])
    built_prog = build_experiment(prog_cfg)
    assert len(built_prog.callbacks) == 1

    prog_dup = _image_classification_config(tmp_path)
    prog_dup.callbacks["p1"] = ComponentConfig(target="progress")
    prog_dup.callbacks["p2"] = ComponentConfig(target="RichProgressBar")
    with pytest.raises(ConfigError, match=r"callbacks\.p2 conflicts with callbacks\.p1"):
        build_experiment(prog_dup)

    # progress + training.enable_progress_bar=False fails early in validate_experiment (before data/model setup).
    prog_disabled = _image_classification_config(tmp_path)
    prog_disabled.training = prog_disabled.training.model_validate(
        {**prog_disabled.training.model_dump(by_alias=True), "enable_progress_bar": False},
    )
    prog_disabled.callbacks["progress"] = ComponentConfig(target="progress")
    with pytest.raises(ConfigError, match=r"callbacks\.progress conflicts with training\.enable_progress_bar=False"):
        validate_experiment(prog_disabled)


def test_build_resolves_anneal_targets_for_single_and_composite_losses(tmp_path: Path) -> None:
    from mlfw.callbacks import Anneal
    from mlfw.losses import CrossEntropyLoss, FocalLoss, InfoNCELoss
    from mlfw.pipeline.callbacks import _resolve_anneal_target
    from mlfw.tasks import ClassificationTask

    # Single loss (including integer label_smoothing: 0 normalized to float) and task weight resolve cleanly.
    cfg = _image_classification_config(tmp_path)
    cfg.training.max_epochs = 4
    cfg.tasks["label"].loss = ComponentConfig(target="cross_entropy", label_smoothing=0)
    cfg.callbacks["anneal_ls"] = ComponentConfig(
        target="anneal",
        task="label",
        parameter="label_smoothing",
        start=0.1,
        end=0.0,
        until=0.5,
    )
    cfg.callbacks["anneal_weight"] = ComponentConfig(
        target="anneal",
        task="label",
        parameter="weight",
        start=0.0,
        end=1.0,
    )
    assert len(build_experiment(cfg).callbacks) == 2

    # CompositeLoss resolves both weights.<term> and <term>.<attribute>.
    comp_cfg = _image_classification_config(tmp_path)
    comp_cfg.training.max_epochs = 4
    comp_cfg.tasks["label"].loss = ComponentConfig(
        target="composite",
        losses={
            "ce": {"_target_": "cross_entropy"},
            "focal": {"_target_": "focal", "gamma": 2.0},
        },
        weights={"ce": 1.0, "focal": 0.5},
    )
    comp_cfg.callbacks["a_weight"] = ComponentConfig(
        target="anneal",
        task="label",
        parameter="weights.focal",
        start=0.0,
        end=1.0,
    )
    comp_cfg.callbacks["a_gamma"] = ComponentConfig(
        target="anneal",
        task="label",
        parameter="focal.gamma",
        start=0.0,
        end=3.0,
    )
    assert len(build_experiment(comp_cfg).callbacks) == 2

    # Fixed InfoNCELoss and FocalLoss expose mutable float attributes; learnable InfoNCELoss does not.
    learnable_task = ClassificationTask(TargetInfo("ctr", classes=("a", "b")))
    learnable_task.loss = InfoNCELoss(temperature=0.1, learnable_temperature=True)
    with pytest.raises(ConfigError, match=r"has no public float parameter 'temperature'"):
        _resolve_anneal_target(Anneal("ctr", "temperature", start=0.1, end=0.05), {"ctr": learnable_task})

    fixed_task = ClassificationTask(TargetInfo("ctr", classes=("a", "b")))
    fixed_task.loss = InfoNCELoss(temperature=0.1, learnable_temperature=False)
    get_t, set_t = _resolve_anneal_target(Anneal("ctr", "temperature", start=0.1, end=0.05), {"ctr": fixed_task})
    assert get_t() == pytest.approx(0.1)
    set_t(0.05)
    assert get_t() == pytest.approx(0.05)

    focal_task = ClassificationTask(TargetInfo("cls", classes=("a", "b")))
    focal_task.set_loss(FocalLoss(gamma=2.0))
    get_g, set_g = _resolve_anneal_target(Anneal("cls", "gamma", start=0.0, end=2.0), {"cls": focal_task})
    set_g(1.25)
    assert get_g() == pytest.approx(1.25)

    with pytest.raises(ConfigError, match=r"label_smoothing must be in \[0\.0, 1\.0\]"):
        CrossEntropyLoss(label_smoothing=1.2)
    with pytest.raises(ConfigError, match=r"label_smoothing must be in \[0\.0, 1\.0\]"):
        CrossEntropyLoss(label_smoothing=-0.1)


def test_build_rejects_invalid_anneal_targets_bounds_and_duplicates(tmp_path: Path) -> None:
    comp_cfg = _image_classification_config(tmp_path)
    comp_cfg.training.max_epochs = 4
    comp_cfg.tasks["label"].loss = ComponentConfig(
        target="composite",
        losses={
            "ce": {"_target_": "cross_entropy"},
            "focal": {"_target_": "focal", "gamma": 2.0},
        },
        weights={"ce": 1.0, "focal": 0.5},
    )

    comp_no_term = comp_cfg.model_copy(deep=True)
    comp_no_term.callbacks["a"] = ComponentConfig(target="anneal", task="label", parameter="gamma", start=0.0, end=1.0)
    with pytest.raises(ConfigError, match=r"composite loss with terms \['ce', 'focal'\]"):
        build_experiment(comp_no_term)

    comp_bad_term = comp_cfg.model_copy(deep=True)
    comp_bad_term.callbacks["a"] = ComponentConfig(
        target="anneal",
        task="label",
        parameter="weights.dice",
        start=0.0,
        end=1.0,
    )
    with pytest.raises(ConfigError, match=r"unknown loss term 'dice'"):
        build_experiment(comp_bad_term)

    dup = _image_classification_config(tmp_path)
    dup.training.max_epochs = 4
    dup.callbacks["a1"] = ComponentConfig(target="anneal", task="label", parameter="weight", start=0.0, end=1.0)
    dup.callbacks["a2"] = ComponentConfig(target="anneal", task="label", parameter="weight", start=0.5, end=1.0)
    with pytest.raises(ConfigError, match=r"callbacks\.a2 conflicts with callbacks\.a1"):
        build_experiment(dup)

    for kwargs, pattern in (
        ({"task": "nope", "parameter": "weight", "start": 0.0, "end": 1.0}, r"Anneal: unknown task 'nope'"),
        ({"task": "label", "parameter": "ignore_index", "start": 0.0, "end": 1.0}, r"must be a float attribute"),
        ({"task": "label", "parameter": "ce.label_smoothing", "start": 0.0, "end": 0.1}, r"not a composite loss"),
        ({"task": "label", "parameter": "weight", "start": -0.1, "end": 1.0}, r"requires nonnegative start/end"),
        (
            {"task": "label", "parameter": "weight", "start": 0.0, "end": 1.0, "after": 3, "until": 2},
            r"ramp end epoch \(2\) must be greater than start epoch \(3\)",
        ),
    ):
        cfg = _image_classification_config(tmp_path)
        cfg.training.max_epochs = 4
        cfg.callbacks["a"] = ComponentConfig(target="anneal", **kwargs)
        with pytest.raises(ConfigError, match=pattern):
            build_experiment(cfg)


@pytest.mark.parametrize(
    ("consumer", "monitor", "task_name", "metric_name"),
    [
        ("ModelCheckpoint", "train/label/accuracy", "label", "accuracy"),
        ("ModelCheckpoint", "train/label/per_class_iou_0", "label", "per_class_iou"),
        ("ModelCheckpoint", "train/label/ci/mean", "label", "ci"),
        ("ModelCheckpoint", "train/label/species/f1/macro", "label/species", "f1/macro"),
        ("ModelCheckpoint", "train/label/species/f1/macro_0", "label/species", "f1/macro"),
        ("EarlyStopping", "train/label/per_class_iou_0", "label", "per_class_iou"),
        ("ReduceLROnPlateau", "train/label/per_class_iou_0", "label", "per_class_iou"),
        ("ReduceLROnPlateau", "train/label/accuracy", "label", "accuracy"),
    ],
)
def test_train_metrics_false_rejects_disabled_train_monitors(
    tmp_path: Path,
    consumer: str,
    monitor: str,
    task_name: str,
    metric_name: str,
) -> None:
    cfg = make_config(tmp_path)
    cfg.training.train_metrics = False
    task_cfg = cfg.tasks.pop("label") if task_name != "label" else cfg.tasks["label"]
    if task_name != "label":
        cfg.tasks[task_name] = task_cfg
    task_cfg.metrics = {
        metric_name: (
            MetricConfig(target="MulticlassJaccardIndex", average="none")
            if metric_name == "per_class_iou"
            else MetricConfig(target="MulticlassAccuracy", average="macro")
        )
    }
    if consumer == "ModelCheckpoint":
        cfg.callbacks["ckpt"] = ComponentConfig(target="ModelCheckpoint", monitor=monitor)
    elif consumer == "EarlyStopping":
        cfg.callbacks["early"] = ComponentConfig(target="EarlyStopping", monitor=monitor)
    else:
        cfg.training.scheduler = SchedulerConfig(target="ReduceLROnPlateau", monitor=monitor)
    with pytest.raises(ConfigError, match=r"training\.train_metrics is false"):
        validate_experiment(cfg)


def test_train_metrics_false_allows_losses_and_val_metrics_and_wires_module(tmp_path: Path) -> None:
    cfg = make_config(tmp_path)
    cfg.training.train_metrics = False
    cfg.tasks["label"].metrics = {
        "accuracy": MetricConfig(target="MulticlassAccuracy", average="macro"),
        "per_class_iou": MetricConfig(target="MulticlassJaccardIndex", average="none"),
    }
    cfg.callbacks["c1"] = ComponentConfig(target="ModelCheckpoint", monitor="train/loss")
    cfg.callbacks["c2"] = ComponentConfig(target="ModelCheckpoint", monitor="train/label/loss")
    cfg.callbacks["c3"] = ComponentConfig(target="ModelCheckpoint", monitor="train/label/loss_ce")
    cfg.callbacks["c4"] = ComponentConfig(target="ModelCheckpoint", monitor="val/label/accuracy")
    cfg.callbacks["c5"] = ComponentConfig(target="ModelCheckpoint", monitor="val/label/per_class_iou_0")
    cfg.callbacks["early"] = ComponentConfig(target="EarlyStopping", monitor="val/label/loss")
    cfg.training.scheduler = SchedulerConfig(target="ReduceLROnPlateau", monitor="val/loss")
    built = build_experiment(cfg)
    assert built.training_module.train_metrics is False


def test_training_compile_compiles_experiment_model_only(tmp_path: Path) -> None:
    cfg = make_config(tmp_path)
    cfg.data.split = ComponentConfig(target="random", val_size=0.25, test_size=0.25, seed=0)
    cfg.export["pt2"] = ComponentConfig(target="pt2")

    default_built = build_experiment(cfg)
    assert default_built.model._compiled_call_impl is None

    cfg.training.compile = True
    try:
        built = build_experiment(cfg)
        assert built.model._compiled_call_impl is not None
        assert not any("_orig_mod" in key for key in built.model.state_dict())
        assert build_test(cfg).model._compiled_call_impl is None
        assert build_export(cfg).model._compiled_call_impl is None
    finally:
        torch._dynamo.reset()


def test_training_compile_runs_train_val_with_ema_and_freeze(tmp_path: Path) -> None:
    cfg = make_config(tmp_path)
    cfg.model = ModelConfig(target=f"{__name__}._BackboneTinyModel")
    cfg.training.compile = True
    cfg.training.max_epochs = 2
    cfg.callbacks["ema"] = ComponentConfig(target="ema", decay=0.9)
    cfg.callbacks["freeze"] = ComponentConfig(target="freeze", modules="encoder", until=1)
    cfg.callbacks["ckpt"] = ComponentConfig(
        target="ModelCheckpoint", dirpath=tmp_path / "ckpts", filename="best", monitor="val/loss", mode="min"
    )
    cfg.run.test = False

    try:
        result = run_experiment(cfg)
    finally:
        torch._dynamo.reset()

    assert torch.isfinite(torch.tensor(result.metrics["val/loss"]))
    assert result.best_checkpoint is not None and result.best_checkpoint.exists()
    saved = torch.load(result.best_checkpoint, map_location="cpu", weights_only=False)
    assert not any("_orig_mod" in key for key in saved["state_dict"])


def _presplit_binary_config(
    tmp_path: Path,
    *,
    train_labels: list[str],
    val_labels: list[str],
    test_labels: list[str],
    classes: list[str] | None = None,
) -> ExperimentConfig:
    split_paths: dict[str, Path] = {}
    for split_name, labels in (("train", train_labels), ("val", val_labels), ("test", test_labels)):
        csv_path = tmp_path / f"{split_name}.csv"
        pd.DataFrame({"feature": [float(i) for i in range(len(labels))], "label": labels}).to_csv(csv_path, index=False)
        split_paths[split_name] = csv_path
    return ExperimentConfig.model_validate(
        {
            "run": {"name": "logit-adj", "output_dir": tmp_path / "run"},
            "data": {
                "source": {"_target_": "table", "path": split_paths},
                "inputs": {"features": {"_target_": f"{__name__}._VectorEncoder", "column": "feature"}},
                "loader": {"batch_size": 2, "num_workers": 0},
            },
            "model": {"_target_": f"{__name__}._TinyModel"},
            "tasks": {
                "label": {
                    "_target_": "classification",
                    "target_encoder": {
                        "_target_": "label",
                        "column": "label",
                        "classes": classes or ["cat", "dog"],
                    },
                    "loss": {"_target_": "logit_adjustment"},
                },
            },
            "training": {
                "optimizer": {"_target_": "SGD", "lr": 0.05},
                "max_epochs": 1,
                "accelerator": "cpu",
                "devices": 1,
            },
        }
    )


def test_logit_adjustment_validate_and_auto_priors_from_train_split_and_composite(tmp_path: Path) -> None:
    from mlfw.losses import CompositeLoss, LogitAdjustmentLoss

    config = _presplit_binary_config(
        tmp_path,
        train_labels=["cat"] * 8 + ["dog"] * 2,
        val_labels=["cat"] * 1 + ["dog"] * 9,
        test_labels=["cat"] * 1 + ["dog"] * 9,
    )
    # Static validation passes without class_priors and without reading data files.
    (tmp_path / "train.csv").unlink()
    validate_experiment(config)

    config = _presplit_binary_config(
        tmp_path,
        train_labels=["cat"] * 8 + ["dog"] * 2,
        val_labels=["cat"] * 1 + ["dog"] * 9,
        test_labels=["cat"] * 1 + ["dog"] * 9,
    )
    built = build_experiment(config)
    loss = built.training_module.tasks["label"].loss
    assert isinstance(loss, LogitAdjustmentLoss)
    expected_log_priors = torch.tensor([0.8, 0.2], dtype=torch.float32).log()
    torch.testing.assert_close(loss.log_priors, expected_log_priors)

    # Inside CompositeLoss, logit_adjustment receives the same train-only priors.
    config.tasks["label"].loss = ComponentConfig.model_validate(
        {
            "_target_": "composite",
            "losses": {
                "la": {"_target_": "logit_adjustment"},
                "ce": {"_target_": "cross_entropy"},
            },
        }
    )
    composite = build_experiment(config).training_module.tasks["label"].loss
    assert isinstance(composite, CompositeLoss)
    la_child = composite.losses["la"]
    assert isinstance(la_child, LogitAdjustmentLoss)
    torch.testing.assert_close(la_child.log_priors, expected_log_priors)

    # Explicit YAML class_priors overrides auto-priors without disagreement error.
    config.tasks["label"].loss = ComponentConfig.model_validate(
        {"_target_": "logit_adjustment", "class_priors": [0.3, 0.7]}
    )
    manual_loss = build_experiment(config).training_module.tasks["label"].loss
    assert isinstance(manual_loss, LogitAdjustmentLoss)
    torch.testing.assert_close(manual_loss.log_priors, torch.tensor([0.3, 0.7], dtype=torch.float32).log())

    # LabelEncoder.count_classes skips missing cells with ignore_index and rejects them without it.
    ignoring = LabelEncoder("y", "label", classes=["cat", "dog"], ignore_index=-100)
    assert ignoring.count_classes(["cat", None, "dog", "cat"]) == [2, 1]
    strict = LabelEncoder("y", "label", classes=["cat", "dog"])
    with pytest.raises(DataError, match="missing label"):
        strict.count_classes(["cat", None, "dog", "cat"])


def test_logit_adjustment_rejects_zero_count_train_class_and_mask_without_manual_priors(tmp_path: Path) -> None:
    from mlfw.losses import LogitAdjustmentLoss

    missing_class_cfg = _presplit_binary_config(
        tmp_path,
        train_labels=["cat", "dog"],
        val_labels=["cat", "bird"],
        test_labels=["dog"],
        classes=["cat", "dog", "bird"],
    )
    with pytest.raises(ConfigError, match="bird"):
        build_experiment(missing_class_cfg)

    seg_cfg = _mask_config(tmp_path)
    seg_cfg.tasks["seg"].target_encoder = ComponentConfig(target="mask", column="img", classes=["bg", "fg"])
    seg_cfg.tasks["seg"].loss = ComponentConfig(target="logit_adjustment")
    with pytest.raises(ConfigError, match="class_priors"):
        build_experiment(seg_cfg)

    seg_cfg.tasks["seg"].loss = ComponentConfig(target="logit_adjustment", class_priors=[0.8, 0.2])
    seg_loss = build_experiment(seg_cfg).training_module.tasks["seg"].loss
    assert isinstance(seg_loss, LogitAdjustmentLoss)
    torch.testing.assert_close(seg_loss.log_priors, torch.tensor([0.8, 0.2], dtype=torch.float32).log())

    binary_cfg = _presplit_binary_config(
        tmp_path,
        train_labels=["cat", "dog"] * 2,
        val_labels=["cat", "dog"],
        test_labels=["cat", "dog"],
    )
    binary_cfg.tasks["label"] = TaskConfig.model_validate(
        {
            "_target_": "binary_classification",
            "target_encoder": {"_target_": "label", "column": "label", "classes": ["cat", "dog"]},
            "loss": {"_target_": "logit_adjustment", "class_priors": [0.8, 0.2]},
        }
    )
    with pytest.raises(ConfigError, match="LogitAdjustmentLoss"):
        build_experiment(binary_cfg)

    multilabel_cfg = _presplit_binary_config(
        tmp_path,
        train_labels=["cat", "dog"] * 2,
        val_labels=["cat", "dog"],
        test_labels=["cat", "dog"],
    )
    multilabel_cfg.tasks["label"] = TaskConfig.model_validate(
        {
            "_target_": "multilabel",
            "target_encoder": {"_target_": "multilabel", "column": "label", "classes": ["cat", "dog"]},
            "loss": {"_target_": "logit_adjustment", "class_priors": [0.8, 0.2]},
        }
    )
    with pytest.raises(ConfigError, match="LogitAdjustmentLoss"):
        build_experiment(multilabel_cfg)


def test_modern_losses_validate_across_supported_tasks(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    config.tasks = {
        "tags": TaskConfig.model_validate(
            {
                "_target_": "multilabel",
                "target_encoder": {"_target_": "multilabel", "column": "label", "classes": ["negative", "positive"]},
                "loss": {"_target_": "asymmetric"},
            }
        ),
        "cls": TaskConfig.model_validate(
            {
                "_target_": "classification",
                "target_encoder": {"_target_": "label", "column": "label", "classes": ["negative", "positive"]},
                "loss": {"_target_": "logit_norm"},
            }
        ),
        "metric": TaskConfig.model_validate(
            {
                "_target_": "metric_learning",
                "embedding_dim": 8,
                "target_encoder": {"_target_": "label", "column": "label", "classes": ["negative", "positive"]},
                "loss": {"_target_": "arcface", "sub_centers": 3},
            }
        ),
        "contrast": TaskConfig.model_validate(
            {
                "_target_": "contrastive",
                "embedding_dim": 8,
                "loss": {"_target_": "siglip"},
            }
        ),
    }
    validate_experiment(config)


def test_logit_adjustment_rejects_missing_train_split_without_manual_priors(tmp_path: Path) -> None:
    from mlfw.core import DatasetInfo
    from mlfw.data import PreparedData
    from mlfw.pipeline.data import InputGrouping
    from mlfw.pipeline.tasks import build_tasks

    config = _presplit_binary_config(
        tmp_path,
        train_labels=["cat", "dog"],
        val_labels=["cat", "dog"],
        test_labels=["cat", "dog"],
    )
    catalog = load_builtin_packages(ComponentCatalog())
    encoder = LabelEncoder("label", "label", classes=["cat", "dog"])
    test_dataset = TableDataset(
        pd.DataFrame({"feature": [0.0, 1.0], "label": ["cat", "dog"]}),
        inputs={"features": _VectorEncoder("feature")},
        targets={"label": encoder},
    )
    prepared = PreparedData(
        datasets={Stage.TEST: test_dataset},
        info=DatasetInfo(
            inputs={"features": InputInfo(name="features", modality=Modality.TEXT)},
            targets={"label": encoder.describe()},
            split_sizes={Stage.TEST: 2},
        ),
    )
    with pytest.raises(ConfigError, match=r"class_priors.*train"):
        build_tasks(config, catalog, prepared=prepared, grouping=InputGrouping(), active_stages=(Stage.TEST,))
