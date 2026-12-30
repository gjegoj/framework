"""Pipeline and checkpoint export integration tests using an isolated in-process Exporter."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torch import Tensor, nn
from typer.testing import CliRunner

from mlfw.cli import create_app
from mlfw.config import ExperimentConfig, format_config_yaml
from mlfw.core import Category, ComponentCatalog, ConfigError, Layout, TensorInfo
from mlfw.export import DeployableModel, Exporter, Pt2Exporter, Runnable, as_outputs
from mlfw.models import ImageModel, Model, TimmModel
from mlfw.pipeline import (
    export_checkpoint,
    load_builtin_packages,
    run_experiment,
    validate_experiment,
)
from mlfw.pipeline.build import build_experiment, build_export, validate_export


class _TinyImageModel(ImageModel):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)

    @property
    def feature_info(self) -> Mapping[str, TensorInfo | None]:
        return {"pooled": TensorInfo(Layout.GLOBAL, 4)}

    def encode_images(self, images: Tensor) -> dict[str, Tensor]:
        return {"pooled": self.conv(images).mean(dim=(-2, -1))}


class _TestExporter(Exporter):
    """Stores a serialized weight fingerprint and runs the exact graph for end-to-end pipeline verification."""

    suffix: ClassVar[str] = "mock"

    def __init__(self, *, tag: str = "v1", atol: float = 1e-4, rtol: float = 1e-3, verify: bool = True) -> None:
        super().__init__(atol=atol, rtol=rtol, verify=verify)
        self.tag = tag
        self._graph: DeployableModel | None = None

    def write(self, graph: DeployableModel, example: tuple[Tensor, ...], path: Path) -> None:
        del example
        self._graph = graph
        first_param = next(graph.parameters())
        path.write_text(f"{self.tag}:{float(first_param.detach().sum()):.6f}", encoding="utf-8")

    def metadata(self, path: Path) -> dict[str, object]:
        del path
        return {"tag": self.tag}

    def load(self, path: Path) -> Runnable:
        del path
        assert self._graph is not None
        graph = self._graph

        def run(tensors: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
            with torch.no_grad():
                return as_outputs(graph(*tensors))

        return run


class _DuplicateExporter(_TestExporter):
    suffix: ClassVar[str] = "mock"


def _catalog_with_exporter() -> ComponentCatalog:
    catalog = load_builtin_packages(ComponentCatalog())
    catalog.registry(Category.MODELS).register("tiny_image")(_TinyImageModel)
    catalog.registry(Category.EXPORT).register("mock")(_TestExporter)
    catalog.registry(Category.EXPORT).register("mock_dup")(_DuplicateExporter)
    return catalog


def _make_dataset_csv(tmp_path: Path, count: int = 8) -> Path:
    img_dir = tmp_path / "images"
    img_dir.mkdir(exist_ok=True)
    rows: list[dict[str, str]] = []
    for index in range(count):
        image_path = img_dir / f"sample_{index}.png"
        if not image_path.exists():
            pixels = np.full((16, 16, 3), fill_value=(index * 25) % 255, dtype=np.uint8)
            Image.fromarray(pixels).save(image_path)
        rows.append({"image_path": str(image_path), "label": "cat" if index % 2 == 0 else "dog"})
    csv_path = tmp_path / "data.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return csv_path


def _base_payload(tmp_path: Path) -> dict[str, object]:
    csv_path = _make_dataset_csv(tmp_path)
    pipeline = {
        "_target_": "albumentations",
        "steps": [
            {"_target_": "Resize", "height": 16, "width": 16},
            {"_target_": "Normalize", "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
            {"_target_": "ToTensorV2"},
        ],
    }
    return {
        "run": {"name": "export-test", "seed": 42, "output_dir": str(tmp_path / "run")},
        "data": {
            "source": {"_target_": "table", "path": str(csv_path)},
            "split": {"_target_": "random", "val_size": 0.25, "test_size": 0.0, "seed": 42},
            "inputs": {"image": {"_target_": "image", "column": "image_path"}},
            "loader": {"batch_size": 2, "num_workers": 0, "pin_memory": False},
        },
        "transforms": {"train": pipeline, "val": pipeline},
        "model": {"_target_": "tiny_image"},
        "tasks": {
            "label": {
                "_target_": "classification",
                "target_encoder": {"_target_": "label", "column": "label", "classes": ["cat", "dog"]},
            }
        },
        "training": {
            "optimizer": {"_target_": "AdamW", "lr": 1e-2},
            "max_epochs": 1,
            "accelerator": "cpu",
            "devices": 1,
        },
        "callbacks": {
            "checkpoint": {
                "_target_": "ModelCheckpoint",
                "dirpath": str(tmp_path / "run" / "checkpoints"),
                "filename": "best",
                "monitor": "val/loss",
                "mode": "min",
                "save_weights_only": True,
            }
        },
        "export": {"mock": {"_target_": "mock", "tag": "trained"}},
    }


def _config_with_export(tmp_path: Path, *, export_override: str | None = None) -> ExperimentConfig:
    payload = _base_payload(tmp_path)
    if export_override is not None:
        tasks = payload["tasks"]
        assert isinstance(tasks, dict)
        tasks["label"]["export"] = export_override
    return ExperimentConfig.model_validate(payload)


def test_validate_experiment_checks_task_export_mode_and_duplicate_suffixes(tmp_path: Path) -> None:
    catalog = _catalog_with_exporter()

    bad_mode = _config_with_export(tmp_path, export_override="sigmoid")
    with pytest.raises(ConfigError, match=r"tasks\.label\.export"):
        validate_experiment(bad_mode, catalog=catalog)

    payload = _base_payload(tmp_path)
    payload["export"] = {"first": {"_target_": "mock"}, "second": {"_target_": "mock_dup"}}
    with pytest.raises(ConfigError, match=r"\.mock"):
        validate_experiment(ExperimentConfig.model_validate(payload), catalog=catalog)


def test_validate_rejects_deprecated_torchscript_before_training(tmp_path: Path) -> None:
    catalog = _catalog_with_exporter()
    payload = _base_payload(tmp_path)
    payload["export"] = {"onnx": {"_target_": "onnx"}, "legacy": {"_target_": "torchscript"}}
    config = ExperimentConfig.model_validate(payload)

    for validate in (validate_experiment, validate_export):
        with pytest.raises(ConfigError, match=r"export\.legacy.*Unknown component 'torchscript' in 'export'"):
            validate(config, catalog=catalog)


def test_run_experiment_exports_best_checkpoint_and_writes_manifest(tmp_path: Path) -> None:
    catalog = _catalog_with_exporter()
    config = _config_with_export(tmp_path)

    result = run_experiment(config, catalog=catalog)
    assert result.best_checkpoint is not None
    assert "mock" in result.exported
    artifact_path = result.exported["mock"]
    assert artifact_path == tmp_path / "run" / "export" / "model.mock"
    assert artifact_path.is_file()

    raw_manifest = (tmp_path / "run" / "export" / "model.json").read_text(encoding="utf-8")
    assert '"mean": [0.485, 0.456, 0.406]' in raw_manifest
    manifest = json.loads(raw_manifest)
    assert manifest["inputs"] == [
        {
            "name": "image",
            "shape": [3, 16, 16],
            "dtype": "float32",
            "normalization": {
                "mean": [0.485, 0.456, 0.406],
                "std": [0.229, 0.224, 0.225],
                "max_pixel_value": 255.0,
            },
        }
    ]
    assert manifest["outputs"][0]["name"] == "label"
    assert manifest["outputs"][0]["mode"] == "softmax"
    assert manifest["outputs"][0]["dtype"] == "float32"
    assert manifest["outputs"][0]["metadata"] == {"semantics": "multiclass", "classes": ["cat", "dog"]}
    assert manifest["artifacts"][0]["metadata"] == {"tag": "trained"}
    assert manifest["artifacts"][0]["parity"]["batches"] == [2, 1]


def test_export_checkpoint_supports_raw_override_and_custom_output_dir(tmp_path: Path) -> None:
    catalog = _catalog_with_exporter()
    config = _config_with_export(tmp_path)
    result = run_experiment(config, catalog=catalog)
    assert result.best_checkpoint is not None

    raw_config = _config_with_export(tmp_path, export_override="raw")
    custom_dir = tmp_path / "reexported"
    manifest = export_checkpoint(
        raw_config,
        checkpoint=result.best_checkpoint,
        output_dir=custom_dir,
        catalog=catalog,
    )
    assert manifest.outputs[0].mode == "raw"
    assert (custom_dir / "model.mock").is_file()
    saved = json.loads((custom_dir / "model.json").read_text(encoding="utf-8"))
    assert saved["outputs"][0]["mode"] == "raw"
    # Weight fingerprint must match what run_experiment exported from the same best checkpoint.
    assert (custom_dir / "model.mock").read_text(encoding="utf-8") == (
        tmp_path / "run" / "export" / "model.mock"
    ).read_text(encoding="utf-8")


def test_export_checkpoint_requires_configured_targets(tmp_path: Path) -> None:
    catalog = _catalog_with_exporter()
    payload = _base_payload(tmp_path)
    payload["export"] = {}
    config = ExperimentConfig.model_validate(payload)
    with pytest.raises(ConfigError, match="No export targets configured"):
        export_checkpoint(config, checkpoint=tmp_path / "missing.ckpt", catalog=catalog)


def test_cli_export_command_end_to_end_with_override(tmp_path: Path) -> None:
    catalog = _catalog_with_exporter()
    config = _config_with_export(tmp_path)
    result = run_experiment(config, catalog=catalog)
    assert result.best_checkpoint is not None

    config_path = tmp_path / "exp.yaml"
    config_path.write_text(format_config_yaml(config), encoding="utf-8")
    out_dir = tmp_path / "cli_export"

    cli_result = CliRunner().invoke(
        create_app(catalog),
        [
            "export",
            "--checkpoint",
            str(result.best_checkpoint),
            "--config",
            str(config_path),
            "--output-dir",
            str(out_dir),
            "tasks.label.export=raw",
        ],
    )
    assert cli_result.exit_code == 0, cli_result.output
    assert "model.mock" in cli_result.output
    manifest = json.loads((out_dir / "model.json").read_text(encoding="utf-8"))
    assert manifest["outputs"][0]["mode"] == "raw"


def test_contrastive_multiview_model_exports_as_single_image_graph(tmp_path: Path) -> None:
    catalog = _catalog_with_exporter()
    payload = _base_payload(tmp_path)
    payload["run"] = {"name": "contrastive", "seed": 42, "output_dir": str(tmp_path / "contrastive")}
    view_pipeline = {
        "_target_": "albumentations",
        "views": 2,
        "steps": [
            {"_target_": "Resize", "height": 16, "width": 16},
            {"_target_": "Normalize", "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]},
            {"_target_": "ToTensorV2"},
        ],
    }
    payload["transforms"] = {"train": view_pipeline, "val": view_pipeline}
    payload["tasks"] = {
        "emb": {
            "_target_": "contrastive",
            "embedding_dim": 8,
            "export": "normalize",
            "loss": {"_target_": "info_nce", "temperature": 0.1},
        }
    }
    payload["callbacks"] = {}
    payload["export"] = {"mock": {"_target_": "mock"}}

    result = run_experiment(ExperimentConfig.model_validate(payload), catalog=catalog)
    manifest = json.loads((tmp_path / "contrastive" / "export" / "model.json").read_text(encoding="utf-8"))
    assert manifest["inputs"][0]["shape"] == [3, 16, 16]
    assert manifest["outputs"][0] == {
        "name": "emb",
        "mode": "normalize",
        "shape": [8],
        "dtype": "float32",
        "metadata": {"semantics": "embedding"},
    }
    assert result.exported["mock"].is_file()


def test_export_checkpoint_protects_input_checkpoint_from_overwrite(tmp_path: Path) -> None:
    catalog = _catalog_with_exporter()
    config = _config_with_export(tmp_path)
    result = run_experiment(config, catalog=catalog)
    assert result.best_checkpoint is not None

    # Save weights directly at <dir>/model.pt2 and configure PT2 second in a multi-format run.
    collide_dir = tmp_path / "collide"
    collide_dir.mkdir()
    ckpt_path = collide_dir / "model.pt2"
    ckpt_bytes = result.best_checkpoint.read_bytes()
    ckpt_path.write_bytes(ckpt_bytes)

    payload = _base_payload(tmp_path)
    payload["export"] = {"mock": {"_target_": "mock"}, "pt2": {"_target_": "pt2"}}
    with pytest.raises(ConfigError, match=r"would overwrite the input checkpoint.*--output-dir"):
        export_checkpoint(
            ExperimentConfig.model_validate(payload),
            checkpoint=ckpt_path,
            output_dir=collide_dir,
            catalog=catalog,
        )
    assert ckpt_path.read_bytes() == ckpt_bytes
    assert not (collide_dir / "model.mock").exists()
    assert not (collide_dir / "model.json").exists()


def test_export_uses_same_split_for_shape_and_normalization_when_val_missing(tmp_path: Path) -> None:
    catalog = _catalog_with_exporter()
    img_dir = tmp_path / "split_images"
    img_dir.mkdir()
    rows: list[dict[str, str]] = []
    for index in range(8):
        path = img_dir / f"img_{index}.png"
        Image.fromarray(np.full((32, 32, 3), fill_value=index * 20, dtype=np.uint8)).save(path)
        rows.append(
            {
                "image_path": str(path),
                "label": "cat" if index % 2 == 0 else "dog",
                "split": "train" if index < 6 else "test",
            }
        )
    csv_path = tmp_path / "split_data.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    payload = _base_payload(tmp_path)
    payload["run"] = {"name": "no-val", "seed": 42, "output_dir": str(tmp_path / "no_val_run")}
    payload["data"] = {
        "source": {"_target_": "table", "path": str(csv_path)},
        "split": {"_target_": "column", "column": "split"},
        "inputs": {"image": {"_target_": "image", "column": "image_path"}},
        "loader": {"batch_size": 2, "num_workers": 0, "pin_memory": False},
    }
    payload["transforms"] = {
        "train": {
            "_target_": "albumentations",
            "steps": [
                {"_target_": "Resize", "height": 16, "width": 16},
                {"_target_": "Normalize", "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]},
                {"_target_": "ToTensorV2"},
            ],
        },
        "test": {
            "_target_": "albumentations",
            "steps": [
                {"_target_": "Resize", "height": 24, "width": 24},
                {"_target_": "Normalize", "mean": [0.1, 0.2, 0.3], "std": [0.4, 0.5, 0.6]},
                {"_target_": "ToTensorV2"},
            ],
        },
    }
    payload["callbacks"] = {}
    payload["training"] = {
        "optimizer": {"_target_": "AdamW", "lr": 1e-2},
        "max_epochs": 1,
        "accelerator": "cpu",
        "devices": 1,
        "limit_val_batches": 0,
    }

    run_experiment(ExperimentConfig.model_validate(payload), catalog=catalog)
    manifest = json.loads((tmp_path / "no_val_run" / "export" / "model.json").read_text(encoding="utf-8"))
    assert manifest["inputs"][0]["shape"] == [3, 24, 24]
    assert manifest["inputs"][0]["normalization"]["mean"] == [0.1, 0.2, 0.3]


def test_export_checkpoint_skips_missing_warm_start_backbone_file(tmp_path: Path) -> None:
    catalog = _catalog_with_exporter()
    warm_start = tmp_path / "warm_start.pt"
    payload = _base_payload(tmp_path)
    payload["run"] = {"name": "timm-export", "seed": 42, "output_dir": str(tmp_path / "timm_run")}
    payload["model"] = {"_target_": "timm", "model_name": "resnet18", "pretrained": False}
    payload["callbacks"] = {
        "checkpoint": {
            "_target_": "ModelCheckpoint",
            "dirpath": str(tmp_path / "timm_run" / "checkpoints"),
            "filename": "best",
            "monitor": "val/loss",
            "mode": "min",
            "save_weights_only": True,
        }
    }
    result = run_experiment(ExperimentConfig.model_validate(payload), catalog=catalog)
    assert result.best_checkpoint is not None

    # Now point model.checkpoint_path at a deleted warm-start file; strict restore must bypass it.
    payload["model"] = {
        "_target_": "timm",
        "model_name": "resnet18",
        "pretrained": False,
        "checkpoint_path": str(warm_start),
    }
    assert not warm_start.exists()
    out_dir = tmp_path / "timm_reexport"
    manifest = export_checkpoint(
        ExperimentConfig.model_validate(payload),
        checkpoint=result.best_checkpoint,
        output_dir=out_dir,
        catalog=catalog,
    )
    assert (out_dir / "model.mock").is_file()
    assert manifest.outputs[0].mode == "softmax"


def test_triplet_contrastive_exports_single_image_encoder(tmp_path: Path) -> None:
    catalog = _catalog_with_exporter()
    img_dir = tmp_path / "triplet_images"
    img_dir.mkdir()
    rows: list[dict[str, str]] = []
    for index in range(6):
        paths = {}
        for role, offset in (("anchor", 10), ("positive", 20), ("negative", 40)):
            path = img_dir / f"{role}_{index}.png"
            Image.fromarray(np.full((16, 16, 3), fill_value=(index * 15 + offset) % 255, dtype=np.uint8)).save(path)
            paths[role] = str(path)
        rows.append(paths)
    csv_path = tmp_path / "triplets.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    pipe = {
        "_target_": "albumentations",
        "inputs": ["anchor", "positive", "negative"],
        "steps": [
            {"_target_": "Resize", "height": 16, "width": 16},
            {"_target_": "Normalize", "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]},
            {"_target_": "ToTensorV2"},
        ],
    }
    payload = _base_payload(tmp_path)
    payload["run"] = {"name": "triplet", "seed": 42, "output_dir": str(tmp_path / "triplet_run")}
    payload["data"] = {
        "source": {"_target_": "table", "path": str(csv_path)},
        "split": {"_target_": "random", "val_size": 0.34, "test_size": 0.0, "seed": 42},
        "inputs": {
            "anchor": {"_target_": "image", "column": "anchor"},
            "positive": {"_target_": "image", "column": "positive"},
            "negative": {"_target_": "image", "column": "negative"},
        },
        "loader": {"batch_size": 2, "num_workers": 0, "pin_memory": False},
    }
    payload["transforms"] = {"train": pipe, "val": pipe}
    payload["model"] = {"_target_": "tiny_image", "inputs": ["anchor", "positive", "negative"]}
    payload["tasks"] = {
        "emb": {
            "_target_": "contrastive",
            "embedding_dim": 4,
            "export": "normalize",
            "loss": {"_target_": "triplet_margin", "margin": 0.5},
        }
    }
    payload["callbacks"] = {}
    payload["export"] = {"pt2": {"_target_": "pt2"}}

    result = run_experiment(ExperimentConfig.model_validate(payload), catalog=catalog)
    manifest = json.loads((tmp_path / "triplet_run" / "export" / "model.json").read_text(encoding="utf-8"))
    assert manifest["inputs"] == [
        {
            "name": "image",
            "shape": [3, 16, 16],
            "dtype": "float32",
            "normalization": {
                "mean": [0.5, 0.5, 0.5],
                "std": [0.5, 0.5, 0.5],
                "max_pixel_value": 255.0,
            },
        }
    ]
    assert manifest["outputs"] == [
        {
            "name": "emb",
            "mode": "normalize",
            "shape": [4],
            "dtype": "float32",
            "metadata": {"semantics": "embedding"},
        }
    ]

    loaded = Pt2Exporter().load(result.exported["pt2"])
    (out,) = loaded((torch.randn(2, 3, 16, 16),))
    assert out.shape == (2, 4)
    torch.testing.assert_close(out.norm(dim=-1), torch.ones(2))


def test_ranking_pairwise_exports_single_image_scorer(tmp_path: Path) -> None:
    catalog = _catalog_with_exporter()
    img_dir = tmp_path / "rank_images"
    img_dir.mkdir()
    rows: list[dict[str, str]] = []
    for index in range(6):
        paths = {}
        for role, offset in (("left", 10), ("right", 50)):
            path = img_dir / f"{role}_{index}.png"
            Image.fromarray(np.full((16, 16, 3), fill_value=(index * 15 + offset) % 255, dtype=np.uint8)).save(path)
            paths[role] = str(path)
        rows.append({**paths, "pref": "left" if index % 2 == 0 else "right"})
    csv_path = tmp_path / "pairs.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    pipe = {
        "_target_": "albumentations",
        "inputs": ["left", "right"],
        "steps": [
            {"_target_": "Resize", "height": 16, "width": 16},
            {"_target_": "Normalize", "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]},
            {"_target_": "ToTensorV2"},
        ],
    }
    payload = _base_payload(tmp_path)
    payload["run"] = {"name": "ranking", "seed": 42, "output_dir": str(tmp_path / "ranking_run")}
    payload["data"] = {
        "source": {"_target_": "table", "path": str(csv_path)},
        "split": {"_target_": "random", "val_size": 0.34, "test_size": 0.0, "seed": 42},
        "inputs": {
            "left": {"_target_": "image", "column": "left"},
            "right": {"_target_": "image", "column": "right"},
        },
        "loader": {"batch_size": 2, "num_workers": 0, "pin_memory": False},
    }
    payload["transforms"] = {"train": pipe, "val": pipe}
    payload["model"] = {"_target_": "tiny_image", "inputs": ["left", "right"]}
    payload["tasks"] = {
        "rank": {
            "_target_": "ranking",
            "target_encoder": {"_target_": "label", "column": "pref", "classes": ["right", "left"]},
            "loss": {"_target_": "margin_ranking", "margin": 0.2},
        }
    }
    payload["callbacks"] = {}
    payload["export"] = {"pt2": {"_target_": "pt2"}}

    result = run_experiment(ExperimentConfig.model_validate(payload), catalog=catalog)
    manifest = json.loads((tmp_path / "ranking_run" / "export" / "model.json").read_text(encoding="utf-8"))
    assert manifest["inputs"] == [
        {
            "name": "image",
            "shape": [3, 16, 16],
            "dtype": "float32",
            "normalization": {
                "mean": [0.5, 0.5, 0.5],
                "std": [0.5, 0.5, 0.5],
                "max_pixel_value": 255.0,
            },
        }
    ]
    assert manifest["outputs"] == [
        {
            "name": "rank",
            "mode": "raw",
            "shape": [1],
            "dtype": "float32",
            "metadata": {"semantics": "score"},
        }
    ]

    loaded = Pt2Exporter().load(result.exported["pt2"])
    (scores,) = loaded((torch.randn(2, 3, 16, 16),))
    assert scores.shape == (2, 1)


def test_grouped_inputs_with_mismatched_normalization_omit_manifest_stats(tmp_path: Path) -> None:
    catalog = _catalog_with_exporter()
    img_dir = tmp_path / "mismatch_images"
    img_dir.mkdir()
    rows: list[dict[str, str]] = []
    for index in range(6):
        paths = {}
        for role, offset in (("left", 10), ("right", 40)):
            path = img_dir / f"{role}_{index}.png"
            Image.fromarray(np.full((16, 16, 3), fill_value=(index * 15 + offset) % 255, dtype=np.uint8)).save(path)
            paths[role] = str(path)
        rows.append({**paths, "pref": "left" if index % 2 == 0 else "right"})
    csv_path = tmp_path / "mismatch.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    pipe_left = {
        "_target_": "albumentations",
        "inputs": ["left"],
        "steps": [
            {"_target_": "Resize", "height": 16, "width": 16},
            {"_target_": "Normalize", "mean": [0.1, 0.1, 0.1], "std": [0.5, 0.5, 0.5]},
            {"_target_": "ToTensorV2"},
        ],
    }
    pipe_right = {
        "_target_": "albumentations",
        "inputs": ["right"],
        "steps": [
            {"_target_": "Resize", "height": 16, "width": 16},
            {"_target_": "Normalize", "mean": [0.9, 0.9, 0.9], "std": [0.5, 0.5, 0.5]},
            {"_target_": "ToTensorV2"},
        ],
    }
    payload = _base_payload(tmp_path)
    payload["run"] = {"name": "mismatch", "seed": 42, "output_dir": str(tmp_path / "mismatch_run")}
    payload["data"] = {
        "source": {"_target_": "table", "path": str(csv_path)},
        "split": {"_target_": "random", "val_size": 0.34, "test_size": 0.0, "seed": 42},
        "inputs": {
            "left": {"_target_": "image", "column": "left"},
            "right": {"_target_": "image", "column": "right"},
        },
        "loader": {"batch_size": 2, "num_workers": 0, "pin_memory": False},
    }
    payload["transforms"] = {"train": [pipe_left, pipe_right], "val": [pipe_left, pipe_right]}
    payload["model"] = {"_target_": "tiny_image", "inputs": ["left", "right"]}
    payload["tasks"] = {
        "rank": {
            "_target_": "ranking",
            "target_encoder": {"_target_": "label", "column": "pref", "classes": ["right", "left"]},
            "loss": {"_target_": "margin_ranking", "margin": 0.2},
        }
    }
    payload["callbacks"] = {}
    payload["export"] = {"mock": {"_target_": "mock"}}

    run_experiment(ExperimentConfig.model_validate(payload), catalog=catalog)
    manifest = json.loads((tmp_path / "mismatch_run" / "export" / "model.json").read_text(encoding="utf-8"))
    assert manifest["inputs"] == [{"name": "image", "shape": [3, 16, 16], "dtype": "float32"}]


def test_custom_model_initial_weight_overrides_apply_only_in_build_export(tmp_path: Path) -> None:
    calls: list[bool] = []

    class _WarmStartImageModel(_TinyImageModel):
        initial_weight_overrides: ClassVar[Mapping[str, object]] = {"pretrained": False}

        def __init__(self, pretrained: bool = False) -> None:
            super().__init__()
            calls.append(pretrained)

    catalog = _catalog_with_exporter()
    catalog.registry(Category.MODELS).register("warm_image")(_WarmStartImageModel)
    payload = _base_payload(tmp_path)
    payload["model"] = {"_target_": "warm_image", "pretrained": True}
    config = ExperimentConfig.model_validate(payload)

    build_experiment(config, catalog=catalog)
    build_export(config, catalog=catalog)
    assert calls == [True, False]


def test_build_export_ignores_training_only_callback_validation_errors(tmp_path: Path) -> None:
    catalog = _catalog_with_exporter()
    payload = _base_payload(tmp_path)
    # LearningRateMonitor without tracking fails validate_experiment, but must not block standalone export.
    payload["callbacks"] = {"lr": {"_target_": "LearningRateMonitor"}}
    payload["tracking"] = {}
    config = ExperimentConfig.model_validate(payload)
    with pytest.raises(ConfigError, match="LearningRateMonitor"):
        validate_experiment(config, catalog=catalog)

    built = build_export(config, catalog=catalog)
    assert "mock" in built.exporters


def test_validate_export_checks_target_encoder_before_loading_data(tmp_path: Path) -> None:
    catalog = _catalog_with_exporter()
    payload: dict[str, Any] = _base_payload(tmp_path)
    payload["data"]["source"]["path"] = str(tmp_path / "does_not_exist.csv")
    payload["tasks"]["label"]["target_encoder"] = {"_target_": "nonexistent_target_encoder"}
    with pytest.raises(ConfigError, match="nonexistent_target_encoder"):
        validate_export(ExperimentConfig.model_validate(payload), catalog=catalog)


def test_build_export_filters_inherited_initial_weight_overrides(tmp_path: Path) -> None:
    class _NarrowTimmModel(TimmModel):
        def __init__(self) -> None:
            super().__init__(model_name="resnet18", pretrained=False)

    catalog = _catalog_with_exporter()
    catalog.registry(Category.MODELS).register("narrow_timm")(_NarrowTimmModel)
    payload = _base_payload(tmp_path)
    payload["model"] = {"_target_": "narrow_timm"}
    built = build_export(ExperimentConfig.model_validate(payload), catalog=catalog)
    assert isinstance(built.model, _NarrowTimmModel)


def test_build_export_allows_small_grouped_dataset_with_drop_last(tmp_path: Path) -> None:
    catalog = _catalog_with_exporter()
    img_dir = tmp_path / "small_rank"
    img_dir.mkdir()
    rows: list[dict[str, str]] = []
    for index in range(4):
        paths = {}
        for role, offset in (("left", 10), ("right", 50)):
            path = img_dir / f"{role}_{index}.png"
            Image.fromarray(np.full((16, 16, 3), fill_value=(index * 15 + offset) % 255, dtype=np.uint8)).save(path)
            paths[role] = str(path)
        rows.append({**paths, "pref": "left" if index % 2 == 0 else "right"})
    csv_path = tmp_path / "small_pairs.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    pipe = {
        "_target_": "albumentations",
        "inputs": ["left", "right"],
        "steps": [
            {"_target_": "Resize", "height": 16, "width": 16},
            {"_target_": "ToTensorV2"},
        ],
    }
    payload = _base_payload(tmp_path)
    payload["data"] = {
        "source": {"_target_": "table", "path": str(csv_path)},
        "split": {"_target_": "random", "val_size": 0.5, "test_size": 0.0, "seed": 42},
        "inputs": {
            "left": {"_target_": "image", "column": "left"},
            "right": {"_target_": "image", "column": "right"},
        },
        "loader": {"batch_size": 32, "drop_last": True, "num_workers": 0, "pin_memory": False},
    }
    payload["transforms"] = {"train": pipe, "val": pipe}
    payload["model"] = {"_target_": "tiny_image", "inputs": ["left", "right"]}
    payload["tasks"] = {
        "rank": {
            "_target_": "ranking",
            "target_encoder": {"_target_": "label", "column": "pref", "classes": ["right", "left"]},
            "loss": {"_target_": "margin_ranking", "margin": 0.2},
        }
    }
    built = build_export(ExperimentConfig.model_validate(payload), catalog=catalog)
    assert "rank" in built.tasks


def test_export_checkpoint_fails_fast_when_checkpoint_missing(tmp_path: Path) -> None:
    catalog = _catalog_with_exporter()
    payload: dict[str, Any] = _base_payload(tmp_path)
    payload["data"]["source"]["path"] = str(tmp_path / "never_opened.csv")
    missing_ckpt = tmp_path / "missing.ckpt"
    with pytest.raises(ConfigError, match=r"Checkpoint file not found"):
        export_checkpoint(ExperimentConfig.model_validate(payload), checkpoint=missing_ckpt, catalog=catalog)


def test_export_non_image_model_and_single_row_val_split(tmp_path: Path) -> None:
    from mlfw.core import InputEncoder, InputInfo, Modality

    class _TabularModel(Model):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Linear(2, 4)

        @property
        def feature_info(self) -> Mapping[str, TensorInfo | None]:
            return {"pooled": TensorInfo(Layout.GLOBAL, 4)}

        def extract_features(self, inputs: Mapping[str, object]) -> dict[str, Tensor]:
            x = inputs["features"]
            assert isinstance(x, Tensor)
            return {"pooled": self.net(x)}

    class _FeaturesEncoder(InputEncoder):
        def __init__(self, column: str) -> None:
            self.column = column

        def describe(self, name: str) -> InputInfo:
            return InputInfo(name=name, modality=Modality.TABULAR)

        def load(self, row: Mapping[str, Any]) -> Any:
            return row[self.column]

        def encode(self, value: Any) -> Tensor:
            assert isinstance(value, str)
            return torch.tensor([float(part) for part in value.split(",")], dtype=torch.float32)

    catalog = _catalog_with_exporter()
    catalog.registry(Category.MODELS).register("tabular")(_TabularModel)
    catalog.registry(Category.INPUTS).register("vec")(_FeaturesEncoder)

    csv_path = tmp_path / "tabular.csv"
    pd.DataFrame(
        [
            {"features": "1.0,2.0", "label": "cat", "split": "train"},
            {"features": "2.0,1.0", "label": "dog", "split": "train"},
            {"features": "0.5,0.5", "label": "cat", "split": "val"},
        ]
    ).to_csv(csv_path, index=False)

    payload: dict[str, object] = {
        "run": {"name": "tabular-export", "seed": 42, "output_dir": str(tmp_path / "tab_run")},
        "data": {
            "source": {"_target_": "table", "path": str(csv_path)},
            "split": {"_target_": "column", "column": "split"},
            "inputs": {"features": {"_target_": "vec", "column": "features"}},
            "loader": {"batch_size": 2, "num_workers": 0, "pin_memory": False},
        },
        "model": {"_target_": "tabular"},
        "tasks": {
            "label": {
                "_target_": "classification",
                "target_encoder": {"_target_": "label", "column": "label", "classes": ["cat", "dog"]},
            }
        },
        "training": {
            "optimizer": {"_target_": "AdamW", "lr": 1e-2},
            "max_epochs": 1,
            "accelerator": "cpu",
            "devices": 1,
        },
        "export": {"mock": {"_target_": "mock"}},
    }
    result = run_experiment(ExperimentConfig.model_validate(payload), catalog=catalog)
    manifest = json.loads((result.run_dir / "export" / "model.json").read_text(encoding="utf-8"))
    assert manifest["inputs"] == [{"name": "features", "shape": [2], "dtype": "float32"}]
    assert manifest["outputs"][0]["shape"] == [2]
