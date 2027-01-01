"""Integration tests for HierarchicalLoss YAML configuration, instantiate resolution, and pipeline assembly."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import torch
from segmentation_models_pytorch.losses import DiceLoss
from torch import nn

from mlfw.config import (
    ComponentConfig,
    ExperimentConfig,
    format_config_yaml,
    instantiate,
    load_config,
    validate_component,
)
from mlfw.core import Batch, Category, ComponentCatalog, ConfigError, ModelOutput, Stage
from mlfw.losses import CompositeLoss, CrossEntropyLoss, FocalLoss, HierarchicalLoss
from mlfw.pipeline import load_builtin_packages, validate_experiment
from mlfw.pipeline.data import build_data
from mlfw.pipeline.tasks import build_tasks


def _write_cls_dataset(tmp_path: Path, classes: list[str]) -> Path:
    rows = []
    for idx, cls_name in enumerate(classes * 2):
        img_name = f"img_{idx}.png"
        cv2.imwrite(str(tmp_path / img_name), np.full((16, 16, 3), (idx * 20) % 255, dtype=np.uint8))
        rows.append(f"{img_name},{cls_name}")
    csv_path = tmp_path / "cls.csv"
    csv_path.write_text("img,label\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return csv_path


def _base_cls_config(tmp_path: Path, loss_block: dict[str, Any], classes: list[str] | None = None) -> ExperimentConfig:
    return ExperimentConfig.model_validate(
        {
            "run": {"name": "hier-in-mem", "output_dir": tmp_path / "out"},
            "model": {"_target_": "timm", "model_name": "resnet18", "pretrained": False},
            "data": {
                "source": {"_target_": "table", "path": tmp_path / "missing.csv"},
                "inputs": {"image": {"_target_": "image", "column": "img"}},
            },
            "tasks": {
                "breed": {
                    "_target_": "classification",
                    "target_encoder": {
                        "_target_": "label",
                        "column": "label",
                        "classes": classes or ["a", "b", "c"],
                    },
                    "loss": loss_block,
                },
            },
            "training": {"optimizer": {"_target_": "SGD", "lr": 0.01}, "max_epochs": 1},
        }
    )


def test_hierarchical_yaml_end_to_end_roundtrip_and_weight_override(
    tmp_path: Path, write_yaml: Callable[[str, str], Path]
) -> None:
    classes = ["greek", "cheddar", "cola", "drinking", "brie", "rye", "wheat", "lemonade"]
    csv_path = _write_cls_dataset(tmp_path, classes)
    cfg_path = write_yaml(
        "exp.yaml",
        f"""
vars:
  ce:
    _target_: cross_entropy
  focal:
    _target_: focal
    gamma: 2.0
run:
  name: hier-test
  output_dir: {tmp_path / "out"}
model:
  _target_: timm
  model_name: resnet18
  pretrained: false
data:
  source: {{_target_: table, path: {csv_path}}}
  split: {{_target_: random, val_size: 0.25, seed: 0}}
  inputs: {{image: {{_target_: image, column: img, root_dir: {tmp_path}}}}}
  loader: {{batch_size: 4, num_workers: 0}}
tasks:
  product:
    _target_: classification
    target_encoder:
      _target_: label
      column: label
      classes: {json.dumps(classes)}
    loss:
      _target_: hierarchical
      hierarchy:
        food:
          dairy:
            yogurt: [greek, drinking]
            cheese: [cheddar, brie]
          bakery:
            bread: [rye, wheat]
        drinks:
          cold:
            soda: [cola, lemonade]
      levels:
        - group: ${{vars.ce}}
        - section: ${{vars.ce}}
        - category: {{_target_: focal, gamma: 1.0}}
        - subcategory: ${{vars.focal}}
      weights:
        group: 0.2
        section: 0.3
        category: 0.5
transforms:
  train:
    _target_: albumentations
    steps: [{{_target_: Normalize}}, {{_target_: ToTensorV2}}]
  val:
    _target_: albumentations
    steps: [{{_target_: Normalize}}, {{_target_: ToTensorV2}}]
training:
  optimizer: {{_target_: SGD, lr: 0.01}}
  max_epochs: 1
""",
    )
    config = load_config(cfg_path)
    rendered_before = format_config_yaml(config)
    catalog = validate_experiment(config)
    prepared, grouping = build_data(config, catalog)
    built = build_tasks(config, catalog, prepared=prepared, grouping=grouping)

    assert format_config_yaml(config) == rendered_before
    reloaded = load_config(write_yaml("reloaded.yaml", rendered_before))
    assert reloaded == config

    task = built.tasks["product"]
    assert isinstance(task.loss, HierarchicalLoss)
    result = task.compute_loss(
        ModelOutput({"product": torch.zeros((1, 8), requires_grad=True)}),
        Batch({}, size=1, targets={"product": torch.tensor([0])}),
        Stage.TRAIN,
    )
    assert set(result.logs) == {"loss_group", "loss_section", "loss_category", "loss_subcategory"}
    expected = (
        0.2 * (-math.log(6 / 8))
        + 0.3 * (-math.log(4 / 8))
        + 0.5 * (1 - 2 / 8) * (-math.log(2 / 8))
        + ((1 - 1 / 8) ** 2) * (-math.log(1 / 8))
    )
    assert math.isclose(result.loss.item(), expected, abs_tol=1e-6)

    # Plain dict weights support standard OmegaConf dot-path overrides.
    overridden = load_config(cfg_path, overrides=["tasks.product.loss.weights.group=0.1"])
    built_override = build_tasks(overridden, catalog, prepared=prepared, grouping=grouping)
    assert isinstance(built_override.tasks["product"].loss, HierarchicalLoss)
    assert built_override.tasks["product"].loss.weights["group"] == 0.1


def test_hierarchical_extends_preserves_inserted_middle_level_order_and_loss(
    tmp_path: Path, write_yaml: Callable[[str, str], Path]
) -> None:
    classes = ["greek", "drinking", "cheddar", "cola"]
    csv_path = _write_cls_dataset(tmp_path, classes)
    tree2_path = tmp_path / "tree2.json"
    tree2_path.write_text(
        json.dumps({"food": ["greek", "drinking", "cheddar"], "drinks": ["cola"]}),
        encoding="utf-8",
    )
    tree3_path = tmp_path / "tree3.json"
    tree3_path.write_text(
        json.dumps(
            {
                "food": {"yogurt": ["greek", "drinking"], "cheese": ["cheddar"]},
                "drinks": {"soda": ["cola"]},
            }
        ),
        encoding="utf-8",
    )

    def _exp_yaml(loss_block: dict[str, Any]) -> str:
        return format_config_yaml(
            ExperimentConfig.model_validate(
                {
                    "run": {"name": "hier-extends", "output_dir": tmp_path / "out"},
                    "model": {"_target_": "timm", "model_name": "resnet18", "pretrained": False},
                    "data": {
                        "source": {"_target_": "table", "path": csv_path},
                        "split": {"_target_": "random", "val_size": 0.25, "seed": 0},
                        "inputs": {"image": {"_target_": "image", "column": "img", "root_dir": tmp_path}},
                        "loader": {"batch_size": 2, "num_workers": 0},
                    },
                    "tasks": {
                        "product": {
                            "_target_": "classification",
                            "target_encoder": {"_target_": "label", "column": "label", "classes": classes},
                            "loss": loss_block,
                        },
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
                    "training": {"optimizer": {"_target_": "SGD", "lr": 0.01}, "max_epochs": 1},
                }
            )
        )

    levels3 = [
        {"group": {"_target_": "cross_entropy"}},
        {"category": {"_target_": "cross_entropy"}},
        {"product": {"_target_": "focal", "gamma": 2.0}},
    ]
    write_yaml(
        "base.yaml",
        _exp_yaml(
            {
                "_target_": "hierarchical",
                "hierarchy": str(tree2_path),
                "levels": [
                    {"group": {"_target_": "cross_entropy"}},
                    {"product": {"_target_": "focal", "gamma": 2.0}},
                ],
                "weights": {"group": 0.2, "product": 1.0},
            }
        ),
    )
    child_path = write_yaml(
        "child.yaml",
        f"""
extends: [base.yaml]
tasks:
  product:
    loss:
      hierarchy: {tree3_path}
      levels: {json.dumps(levels3)}
      weights:
        category: 0.5
""",
    )
    standalone_path = write_yaml(
        "standalone.yaml",
        _exp_yaml(
            {
                "_target_": "hierarchical",
                "hierarchy": str(tree3_path),
                "levels": levels3,
                "weights": {"group": 0.2, "category": 0.5, "product": 1.0},
            }
        ),
    )

    cfg_child = load_config(child_path)
    cfg_standalone = load_config(standalone_path)
    catalog = validate_experiment(cfg_child)
    validate_experiment(cfg_standalone, catalog=catalog)
    prepared, grouping = build_data(cfg_child, catalog)
    child_loss = build_tasks(cfg_child, catalog, prepared=prepared, grouping=grouping).tasks["product"].loss
    standalone_loss = build_tasks(cfg_standalone, catalog, prepared=prepared, grouping=grouping).tasks["product"].loss

    assert isinstance(child_loss, HierarchicalLoss) and isinstance(standalone_loss, HierarchicalLoss)
    assert child_loss.level_names == ("group", "category", "product")
    assert standalone_loss.level_names == ("group", "category", "product")
    assert child_loss.weights == {"group": 0.2, "category": 0.5, "product": 1.0}
    assert isinstance(child_loss.levels["product"], FocalLoss)
    assert isinstance(child_loss.levels["category"], CrossEntropyLoss)

    logits = torch.zeros((1, 4))
    targets = torch.tensor([0])
    assert math.isclose(child_loss(logits, targets).item(), standalone_loss(logits, targets).item(), abs_tol=1e-6)


def test_hierarchical_nested_in_composite_preserves_outer_weight_and_logs(
    tmp_path: Path, write_yaml: Callable[[str, str], Path]
) -> None:
    classes = ["a", "b", "c"]
    csv_path = _write_cls_dataset(tmp_path, classes)
    cfg_path = write_yaml(
        "composite.yaml",
        f"""
run:
  name: hier-composite
  output_dir: {tmp_path / "out"}
model:
  _target_: timm
  model_name: resnet18
  pretrained: false
data:
  source: {{_target_: table, path: {csv_path}}}
  split: {{_target_: random, val_size: 0.3, seed: 0}}
  inputs: {{image: {{_target_: image, column: img, root_dir: {tmp_path}}}}}
  loader: {{batch_size: 2, num_workers: 0}}
tasks:
  breed:
    _target_: classification
    target_encoder: {{_target_: label, column: label, classes: [a, b, c], ignore_index: 255}}
    loss:
      _target_: composite
      losses:
        hier:
          _target_: hierarchical
          hierarchy: {{cat: [a, c], dog: [b]}}
          levels:
            - species: {{_target_: cross_entropy}}
            - breed: {{_target_: cross_entropy}}
          weights:
            species: 0.25
        focal:
          _target_: focal
          gamma: 2.0
      weights:
        hier: 0.6
        focal: 0.4
transforms:
  train:
    _target_: albumentations
    steps: [{{_target_: Normalize}}, {{_target_: ToTensorV2}}]
  val:
    _target_: albumentations
    steps: [{{_target_: Normalize}}, {{_target_: ToTensorV2}}]
training:
  optimizer: {{_target_: SGD, lr: 0.01}}
  max_epochs: 1
""",
    )
    config = load_config(cfg_path)
    before = format_config_yaml(config)
    catalog = validate_experiment(config)
    prepared, grouping = build_data(config, catalog)
    built = build_tasks(config, catalog, prepared=prepared, grouping=grouping)
    assert format_config_yaml(config) == before

    task = built.tasks["breed"]
    assert isinstance(task.loss, CompositeLoss)
    assert task.loss.weights == {"hier": 0.6, "focal": 0.4}
    hier = task.loss.losses["hier"]
    assert isinstance(hier, HierarchicalLoss)
    assert hier.ignore_index == 255
    assert isinstance(hier.levels["species"], CrossEntropyLoss) and hier.levels["species"].ignore_index == -100
    assert isinstance(hier.levels["breed"], CrossEntropyLoss) and hier.levels["breed"].ignore_index == -100
    focal = task.loss.losses["focal"]
    assert isinstance(focal, FocalLoss) and focal.ignore_index == 255 and focal.mode == "multiclass"

    res = task.compute_loss(
        ModelOutput({"breed": torch.zeros((1, 3), requires_grad=True)}),
        Batch({}, size=1, targets={"breed": torch.tensor([2])}),
        Stage.TRAIN,
    )
    assert set(res.logs) == {"loss_hier", "loss_focal"}
    expected_hier = math.log(3.0) + 0.25 * math.log(1.5)
    expected_focal = ((1.0 - 1.0 / 3.0) ** 2) * math.log(3.0)
    assert isinstance(res.logs["loss_hier"], torch.Tensor)
    assert isinstance(res.logs["loss_focal"], torch.Tensor)
    assert math.isclose(res.logs["loss_hier"].item(), expected_hier, abs_tol=1e-6)
    assert math.isclose(res.logs["loss_focal"].item(), expected_focal, abs_tol=1e-6)
    assert math.isclose(res.loss.item(), 0.6 * expected_hier + 0.4 * expected_focal, abs_tol=1e-6)


def test_composite_validation_checks_outer_kwargs_and_unknown_target(tmp_path: Path) -> None:
    # Typo in outer weights is still caught after separating losses.
    typo_cfg = _base_cls_config(
        tmp_path,
        {
            "_target_": "composite",
            "losses": {"ce": {"_target_": "cross_entropy"}},
            "weightz": {"ce": 1.0},
        },
    )
    with pytest.raises(ConfigError, match=r"^\[tasks\.breed\.loss\] .*weightz"):
        validate_experiment(typo_cfg)

    # Unknown outer _target_ keeps standard [section] prefix.
    unknown_cfg = _base_cls_config(tmp_path, {"_target_": "no_such_container"})
    with pytest.raises(ConfigError, match=r"^\[tasks\.breed\.loss\] .*no_such_container"):
        validate_experiment(unknown_cfg)

    # Empty or non-mapping losses fails at [tasks.breed.loss.losses].
    empty_losses_cfg = _base_cls_config(tmp_path, {"_target_": "composite", "losses": {}})
    with pytest.raises(ConfigError, match=r"^\[tasks\.breed\.loss\.losses\]"):
        validate_experiment(empty_losses_cfg)


def test_direct_validate_component_instantiate_alias_explicit_composite_and_custom_name() -> None:
    catalog = load_builtin_packages(ComponentCatalog())
    losses = catalog.lookup(Category.LOSSES)
    losses.register("taxonomy")(HierarchicalLoss)

    tree = {"cat": ["a", "c"], "dog": ["b"]}
    for target in (
        "hierarchical",
        "taxonomy",
        "mlfw.losses.HierarchicalLoss",
        "mlfw.losses.hierarchical.HierarchicalLoss",
    ):
        cfg = ComponentConfig.model_validate(
            {
                "_target_": target,
                "hierarchy": tree,
                "levels": [
                    {"species": {"_target_": "cross_entropy", "weight": [1.0, 2.0]}},
                    {"breed": {"_target_": "focal", "gamma": 2.0, "alpha": [1.0, 1.5, 2.0]}},
                ],
                "weights": {"species": 0.25},
            }
        )
        validate_component(cfg, losses, section="loss", injected=losses.injected_params)
        built = instantiate(cfg, losses, context={"leaf_classes": ["a", "b", "c"]})
        assert isinstance(built, HierarchicalLoss)
        assert built.weights == {"species": 0.25, "breed": 1.0}
        species_ce = built.levels["species"]
        breed_focal = built.levels["breed"]
        assert isinstance(species_ce, CrossEntropyLoss) and isinstance(species_ce.weight, torch.Tensor)
        assert torch.equal(species_ce.weight, torch.tensor([1.0, 2.0]))
        assert isinstance(breed_focal, FocalLoss) and isinstance(breed_focal.alpha, torch.Tensor)
        assert torch.equal(breed_focal.alpha, torch.tensor([1.0, 1.5, 2.0]))

    # Explicit _target_: composite wrapping hierarchical with inline leaf_classes works identically.
    comp_cfg = ComponentConfig.model_validate(
        {
            "_target_": "composite",
            "losses": {
                "h": {
                    "_target_": "hierarchical",
                    "hierarchy": tree,
                    "leaf_classes": ["a", "b", "c"],
                    "levels": [
                        {"species": {"_target_": "cross_entropy"}},
                        {"breed": {"_target_": "cross_entropy"}},
                    ],
                    "weights": {"species": 0.25},
                },
                "ce": {"_target_": "cross_entropy"},
            },
        }
    )
    validate_component(comp_cfg, losses, section="loss", injected=losses.injected_params)
    comp = instantiate(comp_cfg, losses)
    assert isinstance(comp, CompositeLoss)
    assert isinstance(comp.losses["h"], HierarchicalLoss)
    assert comp.losses["h"].weights == {"species": 0.25, "breed": 1.0}

    # A different class registered under 'hierarchical' in a local catalog keeps its own levels untouched.
    class OtherHierarchical(nn.Module):
        def __init__(self, levels: list[int]) -> None:
            super().__init__()
            self.levels = levels

        def forward(self, outputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            return nn.functional.cross_entropy(outputs, targets)

    local_catalog = ComponentCatalog()
    local_losses = local_catalog.registry(Category.LOSSES)
    local_losses.register("hierarchical")(OtherHierarchical)
    other_cfg = ComponentConfig.model_validate({"_target_": "hierarchical", "levels": [1, 2]})
    validate_component(other_cfg, local_losses, section="loss")
    other = instantiate(other_cfg, local_losses)
    assert isinstance(other, OtherHierarchical) and other.levels == [1, 2]


def test_explicit_leaf_classes_list_matches_task_list_and_rejects_permutation(tmp_path: Path) -> None:
    classes = ["a", "b", "c"]
    csv_path = _write_cls_dataset(tmp_path, classes)

    def build_with_leaf_classes(explicit: list[str]) -> HierarchicalLoss:
        config = _base_cls_config(
            tmp_path,
            {
                "_target_": "hierarchical",
                "hierarchy": {"cat": ["a", "c"], "dog": ["b"]},
                "leaf_classes": explicit,
                "levels": [{"species": {"_target_": "cross_entropy"}}, {"breed": {"_target_": "cross_entropy"}}],
            },
            classes=classes,
        )
        config = config.model_copy(
            update={
                "data": config.data.model_copy(
                    update={
                        "source": ComponentConfig.model_validate({"_target_": "table", "path": csv_path}),
                        "split": ComponentConfig.model_validate({"_target_": "random", "val_size": 0.3, "seed": 0}),
                        "inputs": {
                            "image": ComponentConfig.model_validate(
                                {"_target_": "image", "column": "img", "root_dir": tmp_path}
                            )
                        },
                    }
                )
            }
        )
        catalog = validate_experiment(config)
        prepared, grouping = build_data(config, catalog)
        built = build_tasks(config, catalog, prepared=prepared, grouping=grouping)
        loss = built.tasks["breed"].loss
        assert isinstance(loss, HierarchicalLoss)
        return loss

    loss_mod = build_with_leaf_classes(["a", "b", "c"])
    assert loss_mod.leaf_classes == ("a", "b", "c")

    with pytest.raises(ConfigError, match="disagrees with task context"):
        build_with_leaf_classes(["a", "c", "b"])


@pytest.mark.parametrize(
    ("loss_block", "match"),
    [
        (
            {
                "_target_": "hierarchical",
                "hierarchy": {"cat": ["a", "b"]},
                "levels": [{"species": {"_target_": "cross_entropy", "gama": 1}}, {"l": {"_target_": "cross_entropy"}}],
            },
            r"^\[tasks\.breed\.loss\.levels\[0\]\.species\] .*gama",
        ),
        (
            {
                "_target_": "hierarchical",
                "hierarchy": {"cat": ["a", "b"]},
                "levels": [{"species": {"_target_": "no_such_loss"}}, {"l": {"_target_": "cross_entropy"}}],
            },
            r"^\[tasks\.breed\.loss\.levels\[0\]\.species\] .*no_such_loss",
        ),
        (
            {"_target_": "hierarchical", "hierarchy": {"cat": ["a", "b"]}},
            r"missing required parameter.*levels",
        ),
    ],
)
def test_hierarchical_invalid_yaml_fails_in_validate_experiment(
    tmp_path: Path, loss_block: dict[str, Any], match: str
) -> None:
    config = _base_cls_config(tmp_path, loss_block, classes=["a", "b"])
    with pytest.raises(ConfigError, match=match):
        validate_experiment(config)


def test_dice_with_explicit_classes_still_builds_with_leaf_classes_injected(tmp_path: Path) -> None:
    rows = []
    for idx in range(4):
        img_name = f"img_{idx}.png"
        mask_name = f"mask_{idx}.png"
        cv2.imwrite(str(tmp_path / img_name), np.full((32, 32, 3), idx * 40, dtype=np.uint8))
        mask = np.zeros((32, 32), dtype=np.uint8)
        mask[:, 10:20] = 1
        mask[:, 20:] = 2
        cv2.imwrite(str(tmp_path / mask_name), mask)
        rows.append(f"{img_name},{mask_name}")
    csv_path = tmp_path / "seg.csv"
    csv_path.write_text("img,mask\n" + "\n".join(rows) + "\n", encoding="utf-8")

    config = ExperimentConfig.model_validate(
        {
            "run": {"name": "seg-dice-classes", "seed": 0, "output_dir": tmp_path / "out"},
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
                        "classes": ["bg", "cat", "dog"],
                        "ignore_index": 255,
                    },
                    "loss": {"_target_": "dice", "classes": [1, 2]},
                },
            },
            "training": {"optimizer": {"_target_": "SGD", "lr": 0.01}, "max_epochs": 1},
        }
    )
    catalog = validate_experiment(config)
    prepared, grouping = build_data(config, catalog)
    built = build_tasks(config, catalog, prepared=prepared, grouping=grouping)
    loss = built.tasks["mask"].loss
    assert isinstance(loss, DiceLoss)
    assert built.tasks["mask"].loss_kwargs()["leaf_classes"] == ["bg", "cat", "dog"]
