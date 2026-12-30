"""End-to-end export tests across real backbones, EMA checkpoints, hooks, segmentation, and mobile runtimes."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from mlfw.config import ComponentConfig, ExperimentConfig, load_config
from mlfw.core import TargetInfo
from mlfw.export import DeployableModel, MnnExporter, OnnxExporter, export_model
from mlfw.models import LinearHead, TimmModel
from mlfw.pipeline import export_checkpoint, resolve_task_export, run_experiment
from mlfw.tasks import BinnedRegressionTask

pytestmark = pytest.mark.e2e


def test_ema_full_checkpoint_and_post_fit_export_match(
    classification_config: Callable[[], Path],
    tmp_path: Path,
) -> None:
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    config = load_config(classification_config())
    config.training.max_epochs = 2
    config.callbacks["ema"] = ComponentConfig(target="ema", decay=0.5)
    config.export["onnx"] = ComponentConfig(target="onnx", opset=18)

    result = run_experiment(config)
    assert result.best_checkpoint is not None and result.best_checkpoint.is_file()
    assert result.exported["onnx"].is_file()

    manifest = json.loads((result.run_dir / "export" / "model.json").read_text(encoding="utf-8"))
    assert manifest["inputs"][0]["normalization"] == {
        "mean": [0.0, 0.0, 0.0],
        "std": [1.0, 1.0, 1.0],
        "max_pixel_value": 255.0,
    }
    output = manifest["outputs"][0]
    assert output["dtype"] == "float32"
    assert output["metadata"]["semantics"] == "multiclass"
    parity = manifest["artifacts"][0]["parity"]
    assert parity["atol"] == 1e-4
    assert parity["rtol"] == 1e-3

    reexport_dir = tmp_path / "reexport"
    export_checkpoint(config, checkpoint=result.best_checkpoint, output_dir=reexport_dir)

    sample = (torch.randn(3, 3, 16, 16),)
    (from_fit,) = OnnxExporter().load(result.exported["onnx"])(sample)
    (from_ckpt,) = OnnxExporter().load(reexport_dir / "model.onnx")(sample)
    torch.testing.assert_close(from_fit, from_ckpt, atol=1e-6, rtol=1e-6)


def test_smp_multitask_with_feature_hooks_segmentation_and_cosine_head_exports(tmp_path: Path) -> None:
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    mask = np.indices((32, 32)).sum(axis=0).astype(np.uint8) % 2
    Image.fromarray(mask).save(tmp_path / "mask.png")
    rows = []
    for idx in range(8):
        img_path = img_dir / f"{idx}.png"
        Image.fromarray(np.full((32, 32, 3), (idx * 25) % 255, dtype=np.uint8)).save(img_path)
        rows.append(
            {
                "image": str(img_path),
                "mask": "mask.png",
                "label": "dark" if idx % 2 == 0 else "bright",
                "split": "train" if idx < 4 else "val",
            }
        )
    csv_path = tmp_path / "data.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    pipe = {
        "_target_": "albumentations",
        "steps": [
            {"_target_": "Normalize", "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]},
            {"_target_": "ToTensorV2"},
        ],
    }
    payload: dict[str, Any] = {
        "run": {"name": "smp-export", "seed": 42, "output_dir": str(tmp_path / "run")},
        "data": {
            "source": {"_target_": "table", "path": str(csv_path)},
            "split": {"_target_": "column", "column": "split"},
            "inputs": {"image": {"_target_": "image", "column": "image"}},
            "loader": {"batch_size": 2, "num_workers": 0, "pin_memory": False},
        },
        "transforms": {"train": pipe, "val": pipe},
        "model": {
            "_target_": "smp",
            "arch": "unet",
            "encoder_name": "resnet18",
            "encoder_weights": None,
            "features": {"early": "encoder.layer2"},
        },
        "tasks": {
            "region": {
                "_target_": "segmentation",
                "target_encoder": {
                    "_target_": "mask",
                    "column": "mask",
                    "root_dir": str(tmp_path),
                    "classes": ["background", "foreground"],
                },
            },
            "shade": {
                "_target_": "classification",
                "target_encoder": {"_target_": "label", "column": "label", "classes": ["dark", "bright"]},
                "head": {
                    "_target_": "mlp",
                    "source": "early",
                    "pooling": "avg",
                    "hidden_features": [16],
                },
            },
            "cosine_cls": {
                "_target_": "classification",
                "target_encoder": {"_target_": "label", "column": "label", "classes": ["dark", "bright"]},
                "head": {"_target_": "cosine"},
            },
        },
        "training": {
            "optimizer": {"_target_": "AdamW", "lr": 1e-3},
            "max_epochs": 1,
            "accelerator": "cpu",
            "devices": 1,
        },
        "export": {
            "onnx": {"_target_": "onnx", "opset": 18},
            "pt2": {"_target_": "pt2"},
        },
    }

    result = run_experiment(ExperimentConfig.model_validate(payload))
    assert set(result.exported) == {"onnx", "pt2"}
    for path in result.exported.values():
        assert path.is_file()

    manifest = json.loads((result.run_dir / "export" / "model.json").read_text(encoding="utf-8"))
    by_name = {item["name"]: item for item in manifest["outputs"]}
    assert by_name["region"]["mode"] == "softmax"
    assert by_name["region"]["shape"] == [2, 32, 32]
    assert by_name["region"]["dtype"] == "float32"
    assert by_name["region"]["metadata"]["semantics"] == "multiclass"
    assert by_name["shade"]["mode"] == "softmax"
    assert by_name["shade"]["shape"] == [2]
    assert by_name["shade"]["metadata"]["semantics"] == "multiclass"
    assert by_name["cosine_cls"]["mode"] == "raw"
    assert by_name["cosine_cls"]["shape"] == [2]
    assert by_name["cosine_cls"]["metadata"]["cosines"] is True

    outputs = OnnxExporter().load(result.exported["onnx"])((torch.randn(3, 3, 32, 32),))
    assert [tuple(out.shape) for out in outputs] == [(3, 2, 32, 32), (3, 2), (3, 2)]


def test_mnn_fp16_exports_real_timm_multi_output_binned_regression_and_unseen_batch(tmp_path: Path) -> None:
    pytest.importorskip("MNN")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxscript")
    torch.manual_seed(0)
    model = TimmModel("resnet18", pretrained=False)
    task = BinnedRegressionTask(
        TargetInfo("coords", num_outputs=2, value_range=(0.0, 1.0)),
        num_bins=4,
    )
    model.add_head("coords", "embedding", LinearHead(model.encoder.num_features, 8))
    example = (torch.randn(2, 3, 32, 32),)

    exp_mode, exp_post, exp_meta = resolve_task_export(task, "expected")
    exp_graph = DeployableModel(model, ["image"], {"coords": exp_post})
    exporter = MnnExporter(fp16=True, opset=18)
    export_model(
        exp_graph,
        example,
        {"mnn": exporter},
        tmp_path / "expected",
        output_modes={"coords": exp_mode},
        output_metadata={"coords": exp_meta},
    )
    x5 = torch.randn(5, 3, 32, 32)
    exp_graph.eval()
    with torch.no_grad():
        expected5 = exp_graph(x5)
    (out5,) = exporter.load(tmp_path / "expected.mnn")((x5,))
    assert out5.shape == (5, 2)
    torch.testing.assert_close(out5, expected5, atol=1e-2, rtol=1e-2)

    raw_mode, raw_post, raw_meta = resolve_task_export(task, "raw")
    raw_graph = DeployableModel(model, ["image"], {"coords": raw_post})
    export_model(
        raw_graph,
        example,
        {"mnn": MnnExporter(fp16=True, opset=18)},
        tmp_path / "raw",
        output_modes={"coords": raw_mode},
        output_metadata={"coords": raw_meta},
    )
    raw_manifest = json.loads((tmp_path / "raw.json").read_text(encoding="utf-8"))
    raw_out = raw_manifest["outputs"][0]
    assert raw_out["shape"] == [8]
    assert raw_out["metadata"]["num_outputs"] == 2
    assert len(raw_out["metadata"]["bin_centers"]) == 4


def test_attach_new_head_with_frozen_backbone_and_carryover_head_exports_both(tmp_path: Path) -> None:
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    old_classes = [f"c{i}" for i in range(10)]
    new_classes = ["alpha", "beta", "gamma"]
    rows_base: list[dict[str, str]] = []
    rows_new: list[dict[str, str]] = []
    rng = np.random.default_rng(7)
    for index in range(10):
        img_path = img_dir / f"{index}.png"
        Image.fromarray(rng.integers(0, 255, (16, 16, 3), dtype=np.uint8)).save(img_path)
        rows_base.append({"image": str(img_path), "old_label": old_classes[index]})
        rows_new.append({"image": str(img_path), "new_label": new_classes[index % len(new_classes)]})

    base_csv = tmp_path / "base.csv"
    new_csv = tmp_path / "new.csv"
    pd.DataFrame(rows_base).to_csv(base_csv, index=False)
    pd.DataFrame(rows_new).to_csv(new_csv, index=False)

    transform = {
        "_target_": "albumentations",
        "steps": [{"_target_": "Normalize"}, {"_target_": "ToTensorV2"}],
    }
    base_cfg = ExperimentConfig.model_validate(
        {
            "run": {"name": "base", "output_dir": str(tmp_path / "base_run")},
            "data": {
                "source": {"_target_": "table", "path": str(base_csv)},
                "split": {"_target_": "random", "val_size": 0.2, "seed": 0},
                "inputs": {"image": {"_target_": "image", "column": "image"}},
                "loader": {"batch_size": 4, "num_workers": 0},
            },
            "transforms": {"train": transform, "val": transform},
            "model": {"_target_": "timm", "model_name": "resnet18", "pretrained": False},
            "tasks": {
                "old_task": {
                    "_target_": "classification",
                    "target_encoder": {"_target_": "label", "column": "old_label", "classes": old_classes},
                    "export": "softmax",
                }
            },
            "training": {"optimizer": {"_target_": "SGD", "lr": 0.05}, "max_epochs": 1},
            "callbacks": {
                "checkpoint": {
                    "_target_": "ModelCheckpoint",
                    "dirpath": str(tmp_path / "base_ckpts"),
                    "filename": "best",
                }
            },
        }
    )
    base_result = run_experiment(base_cfg)
    assert base_result.best_checkpoint is not None
    base_payload = torch.load(base_result.best_checkpoint, map_location="cpu", weights_only=False)
    base_state = base_payload["state_dict"]

    # Stage 2: CSV has NO old_label column; freeze encoder + old_task head, train only new_task, export both.
    stage2_cfg = ExperimentConfig.model_validate(
        {
            "run": {
                "name": "stage2",
                "output_dir": str(tmp_path / "stage2_run"),
                "checkpoint": str(base_result.best_checkpoint),
                "allow_missing": ["heads.new_task"],
            },
            "data": {
                "source": {"_target_": "table", "path": str(new_csv)},
                "split": {"_target_": "random", "val_size": 0.2, "seed": 0},
                "inputs": {"image": {"_target_": "image", "column": "image"}},
                "loader": {"batch_size": 4, "num_workers": 0},
            },
            "transforms": {"train": transform, "val": transform},
            "model": {"_target_": "timm", "model_name": "resnet18", "pretrained": False},
            "tasks": {
                "old_task": {
                    "_target_": "classification",
                    "weight": 0.0,
                    "target_encoder": {"_target_": "label", "column": None, "classes": old_classes},
                    "export": "softmax",
                },
                "new_task": {
                    "_target_": "classification",
                    "target_encoder": {"_target_": "label", "column": "new_label", "classes": new_classes},
                    "export": "softmax",
                },
            },
            "training": {"optimizer": {"_target_": "SGD", "lr": 0.1}, "max_epochs": 2},
            "callbacks": {
                "freeze": {"_target_": "freeze", "modules": ["encoder", "heads.old_task"], "train_bn": False},
                "checkpoint": {
                    "_target_": "ModelCheckpoint",
                    "dirpath": str(tmp_path / "stage2_ckpts"),
                    "filename": "best",
                },
            },
            "export": {"onnx": {"_target_": "onnx", "opset": 18}},
        }
    )
    from lightning import seed_everything

    from mlfw.pipeline.build import build_experiment

    seed_everything(stage2_cfg.run.seed, workers=True)
    initial_new_head = build_experiment(stage2_cfg).model.state_dict()["heads.new_task.fc.weight"].detach().clone()

    stage2_result = run_experiment(stage2_cfg)
    assert stage2_result.best_checkpoint is not None
    assert stage2_result.exported["onnx"].is_file()

    stage2_payload = torch.load(stage2_result.best_checkpoint, map_location="cpu", weights_only=False)
    stage2_state = stage2_payload["state_dict"]

    # Encoder and old_task head must be bit-for-bit identical to the base checkpoint.
    for key, value in base_state.items():
        if key.startswith(("model.encoder.", "model.heads.old_task.")):
            assert torch.equal(stage2_state[key], value), f"Frozen tensor changed: {key}"
    # The newly attached head must actually train.
    assert not torch.equal(stage2_state["model.heads.new_task.fc.weight"], initial_new_head)

    # Exported manifest and ONNX runtime outputs include both heads with expected classes and softmax mode.
    manifest = json.loads((stage2_result.run_dir / "export" / "model.json").read_text(encoding="utf-8"))
    outputs_by_name = {entry["name"]: entry for entry in manifest["outputs"]}
    assert list(outputs_by_name) == ["old_task", "new_task"]
    assert outputs_by_name["old_task"]["mode"] == "softmax"
    assert outputs_by_name["old_task"]["metadata"]["classes"] == old_classes
    assert outputs_by_name["new_task"]["mode"] == "softmax"
    assert outputs_by_name["new_task"]["metadata"]["classes"] == new_classes

    onnx_outputs = OnnxExporter().load(stage2_result.exported["onnx"])((torch.randn(2, 3, 16, 16),))
    assert [tuple(out.shape) for out in onnx_outputs] == [(2, 10), (2, 3)]
    torch.testing.assert_close(onnx_outputs[0].sum(dim=1), torch.ones(2), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(onnx_outputs[1].sum(dim=1), torch.ones(2), atol=1e-5, rtol=1e-5)

    # Standalone export_checkpoint also works with the carry-over column=None head.
    standalone_manifest = export_checkpoint(
        stage2_cfg,
        checkpoint=stage2_result.best_checkpoint,
        output_dir=tmp_path / "standalone_export",
    )
    assert [out.name for out in standalone_manifest.outputs] == ["old_task", "new_task"]
