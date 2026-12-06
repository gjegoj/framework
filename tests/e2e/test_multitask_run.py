"""One shared SMP encoder trained by dense segmentation and an intermediate classification head."""

from collections.abc import Callable
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from PIL import Image

from mlfw.config import ExperimentConfig, load_config
from mlfw.core import Batch, ModelOutput
from mlfw.pipeline import run_experiment
from mlfw.pipeline.build import build_experiment

pytestmark = pytest.mark.e2e


@pytest.fixture
def multitask_config(
    classification_config: Callable[[], Path],
    tmp_path: Path,
) -> ExperimentConfig:
    config_path = classification_config()
    raw = yaml.safe_load(config_path.read_text())
    manifest_path = raw["data"]["source"]["path"]
    manifest = pd.read_csv(manifest_path)
    mask = np.indices((16, 16)).sum(axis=0).astype(np.uint8) % 2
    mask[0] = 255
    Image.fromarray(mask).save(tmp_path / "mask.png")
    alternate = np.indices((16, 16))[0].astype(np.uint8) % 3
    Image.fromarray(alternate).save(tmp_path / "parts.png")
    manifest["mask"] = "mask.png"
    manifest["parts"] = "parts.png"
    manifest.to_csv(manifest_path, index=False)
    for transform in raw["transforms"].values():
        transform["steps"].insert(0, {"_target_": "Resize", "height": 32, "width": 32})
    raw["model"] = {
        "_target_": "smp",
        "arch": "unet",
        "encoder_name": "resnet18",
        "encoder_weights": None,
        "features": {"early": "encoder.layer2"},
    }
    raw["tasks"]["shade"].update(
        weight=0.25,
        head={
            "_target_": "mlp",
            "source": "early",
            "pooling": "avg",
            "hidden_features": [16],
            "activation": "gelu",
            "features": {"hidden": "fc1"},
        },
    )
    raw["tasks"]["region"] = {
        "_target_": "segmentation",
        "weight": 1.5,
        "target_encoder": {
            "_target_": "mask",
            "column": "mask",
            "root_dir": str(tmp_path),
            "classes": ["background", "foreground"],
            "ignore_index": 255,
        },
        "metrics": {"iou": {"_target_": "MulticlassJaccardIndex"}},
    }
    raw["tasks"]["parts"] = {
        "_target_": "segmentation",
        "weight": 0.75,
        "target_encoder": {
            "_target_": "mask",
            "column": "parts",
            "root_dir": str(tmp_path),
            "classes": ["background", "head", "body"],
        },
        "metrics": {"accuracy": {"_target_": "MulticlassAccuracy"}},
    }
    raw["callbacks"] = {}
    raw["training"].update(enable_checkpointing=False, limit_train_batches=1, limit_val_batches=1, limit_test_batches=1)
    config_path.write_text(yaml.safe_dump(raw))
    return load_config(config_path)


def test_smp_multitask_forward_backward_and_per_task_metrics(multitask_config: ExperimentConfig) -> None:
    config = multitask_config
    torch.manual_seed(config.run.seed)
    built = build_experiment(config)
    module = built.training_module
    batch = cast(Batch, next(iter(built.data.train_dataloader())))
    output = cast(ModelOutput, module.model(batch.inputs))
    assert output.outputs["shade"].shape == (4, 2)
    assert output.outputs["region"].shape == (4, 2, 32, 32)
    assert output.outputs["parts"].shape == (4, 3, 32, 32)
    assert output.features["early"].shape == (4, 128, 4, 4)
    assert output.head_features["shade"]["hidden"].shape == (4, 16)

    hidden = output.head_features["shade"]["hidden"]
    expected = module.model.get_submodule("heads.shade.fc2")(torch.nn.functional.gelu(hidden))
    torch.testing.assert_close(output.outputs["shade"], expected)

    # Differentiate each task separately to check exactly which branches it trains.
    tasks = ("shade", "region", "parts")
    encoder_weight = module.model.get_parameter("encoder.conv1.weight")
    decoder_weight = next(module.model.get_submodule("decoder").parameters())
    head_weights = [next(module.model.get_submodule(f"heads.{task}").parameters()) for task in tasks]
    for task in tasks:
        loss = torch.nn.functional.cross_entropy(output.outputs[task], batch.targets[task], ignore_index=255)
        encoder_grad, decoder_grad, *head_grads = torch.autograd.grad(
            loss, (encoder_weight, decoder_weight, *head_weights), allow_unused=True, retain_graph=task != tasks[-1]
        )
        assert encoder_grad is not None and encoder_grad.abs().sum() > 0
        if task == "shade":
            assert decoder_grad is None
        else:
            assert decoder_grad is not None and decoder_grad.abs().sum() > 0
        for head_name, head_grad in zip(tasks, head_grads, strict=True):
            if head_name == task:
                assert head_grad is not None and head_grad.abs().sum() > 0
            else:
                assert head_grad is None

    result = run_experiment(config)
    for stage in ("train", "val", "test"):
        assert 0.0 <= result.metrics[f"{stage}/shade/accuracy"] <= 1.0
        assert 0.0 <= result.metrics[f"{stage}/region/iou"] <= 1.0
        assert 0.0 <= result.metrics[f"{stage}/parts/accuracy"] <= 1.0
        expected = (
            0.25 * result.metrics[f"{stage}/shade/loss"]
            + 1.5 * result.metrics[f"{stage}/region/loss"]
            + 0.75 * result.metrics[f"{stage}/parts/loss"]
        )
        assert result.metrics[f"{stage}/loss"] == pytest.approx(expected)
