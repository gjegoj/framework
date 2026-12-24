"""Unit tests for isolated ComponentCatalog bootstrap and fallback filters."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from mlfw.config import ComponentConfig, inspect_callable, instantiate, load_config
from mlfw.core import Category, ComponentCatalog, Registry, RegistryError
from mlfw.pipeline import load_builtin_packages, validate_experiment


def test_standalone_registry_keeps_its_inputs_after_bootstrap() -> None:
    registry = Registry[object]("custom")

    @registry.register("tensor_type")
    def tensor_type(value: torch.Tensor) -> type:
        return type(value)

    load_builtin_packages()
    assert instantiate(ComponentConfig(target="tensor_type", value=[1.0]), registry) is list


def test_load_builtin_packages_populates_fresh_isolated_catalog() -> None:
    catalog = ComponentCatalog()

    load_builtin_packages(catalog)

    expected_categories = {
        Category.SOURCES,
        Category.SPLITS,
        Category.INPUTS,
        Category.TARGETS,
        Category.SAMPLERS,
        Category.TRANSFORMS,
        Category.MODELS,
        Category.HEADS,
        Category.TASKS,
        Category.LOSSES,
        Category.METRICS,
        Category.OPTIMIZERS,
        Category.SCHEDULERS,
        Category.CALLBACKS,
        Category.TRACKING,
    }
    assert expected_categories <= set(catalog.categories())
    assert torch.Tensor in catalog.type_coercers()

    assert catalog.registry(Category.SOURCES).get("table") is not None
    assert catalog.registry(Category.TARGETS).get("label") is not None
    assert catalog.registry(Category.MODELS).get("timm") is not None
    assert catalog.registry(Category.HEADS).get("linear") is not None
    assert catalog.registry(Category.TASKS).get("classification") is not None
    assert catalog.registry(Category.LOSSES).get("focal") is not None
    assert catalog.registry(Category.METRICS).get("MulticlassAccuracy") is not None
    assert catalog.registry(Category.OPTIMIZERS).get("AdamW") is not None
    assert catalog.registry(Category.SCHEDULERS).get("CosineAnnealingLR") is not None
    assert catalog.registry(Category.CALLBACKS).get("ModelCheckpoint") is not None
    assert catalog.registry(Category.TRANSFORMS).get("albumentations") is not None
    assert catalog.registry(Category.TRANSFORMS).get("OneOf") is not None


def test_load_builtin_packages_is_idempotent_on_isolated_catalog() -> None:
    expected_tasks = [
        "binary_classification",
        "binary_segmentation",
        "binned_regression",
        "classification",
        "contrastive",
        "metric_learning",
        "multilabel",
        "ranking",
        "regression",
        "segmentation",
    ]
    catalog = ComponentCatalog()
    load_builtin_packages(catalog)
    load_builtin_packages(catalog)
    assert catalog.registry(Category.TASKS).names() == expected_tasks

    catalog.clear()
    assert catalog.categories() == []

    load_builtin_packages(catalog)
    assert catalog.registry(Category.TASKS).names() == expected_tasks


@pytest.mark.parametrize(
    ("category", "invalid_name"),
    [
        (Category.TRANSFORMS, "save"),
        (Category.LOSSES, "Linear"),
        (Category.METRICS, "functional"),
        (Category.OPTIMIZERS, "Optimizer"),
        (Category.SCHEDULERS, "LRScheduler"),
        (Category.CALLBACKS, "Callback"),
    ],
)
def test_fallback_filters_reject_non_component_symbols(category: Category, invalid_name: str) -> None:
    catalog = ComponentCatalog()
    load_builtin_packages(catalog)

    with pytest.raises(RegistryError):
        catalog.registry(category).get(invalid_name)


def test_timm_backbone_introspection_does_not_leak_partial_docstring() -> None:
    catalog = ComponentCatalog()
    load_builtin_packages(catalog)

    summary = inspect_callable(catalog.registry(Category.MODELS).get("timm"))
    assert summary.description
    assert not summary.description.startswith("partial(")


def test_shipped_configs_load_and_validate_against_builtin_catalog() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    config_files = sorted((repo_root / "configs").glob("*.yaml"))
    assert config_files

    catalog = ComponentCatalog()
    load_builtin_packages(catalog)
    for config_path in config_files:
        validate_experiment(load_config(config_path), catalog=catalog)


def test_classification_recipe_follows_run_name_and_replaces_optimizer() -> None:
    path = Path(__file__).resolve().parents[3] / "configs" / "classification.yaml"
    overrides = ["run.name=birds", "training.optimizer={_target_: SGD, lr: 0.1}"]
    config = load_config(path, overrides)
    assert config.run.project == "image-classification"
    assert config.run.output_dir == Path("runs/image-classification/birds")
    assert config.callbacks["checkpoint"].extra_kwargs()["dirpath"] == "runs/image-classification/birds/checkpoints"
    assert config.training.optimizer == ComponentConfig(target="SGD", lr=0.1)
