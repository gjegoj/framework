"""End-to-end PEFT adapter training, EMA, resume, standalone test, and merged ONNX export."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import timm
import torch
import yaml

from mlfw.config import load_config
from mlfw.pipeline import evaluate_checkpoint, export_checkpoint, run_experiment

pytest.importorskip("peft")
onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
pytest.importorskip("onnxscript")

pytestmark = pytest.mark.e2e

_ADAPTER_CONFIGS: list[tuple[str, dict[str, Any]]] = [
    (
        "lora",
        {"_target_": "lora", "module": "encoder", "target_modules": ["conv2"], "r": 4, "alpha": 8, "train_bn": False},
    ),
    (
        "dora",
        {
            "_target_": "lora",
            "module": "encoder",
            "target_modules": ["conv2"],
            "r": 4,
            "alpha": 8,
            "use_dora": True,
            "use_rslora": True,
            "train_bn": False,
        },
    ),
    (
        "oft",
        {"_target_": "oft", "module": "encoder", "target_modules": ["conv2"], "oft_block_size": 8, "train_bn": False},
    ),
    (
        "loha",
        {"_target_": "loha", "module": "encoder", "target_modules": ["conv2"], "r": 4, "alpha": 8, "train_bn": False},
    ),
    (
        "lokr",
        {"_target_": "lokr", "module": "encoder", "target_modules": ["conv2"], "r": 4, "alpha": 8, "train_bn": False},
    ),
]
_FORBIDDEN_ONNX_TOKENS = ("base_layer", "lora_", "oft_", "hada_", "lokr_")


def _assert_no_adapter_weights(onnx_path: Path) -> None:
    model = onnx.load(str(onnx_path))
    init_names = [item.name for item in model.graph.initializer]
    assert not any(token in init_name.lower() for init_name in init_names for token in _FORBIDDEN_ONNX_TOKENS)


@pytest.mark.parametrize(("name", "adapter_cfg"), _ADAPTER_CONFIGS, ids=[name for name, _ in _ADAPTER_CONFIGS])
def test_adapter_e2e_trains_resumes_tests_and_exports_merged_onnx(
    name: str,
    adapter_cfg: dict[str, Any],
    classification_config: Callable[[], Path],
    tmp_path: Path,
) -> None:
    config_path = classification_config()
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    raw["run"]["name"] = f"{name}-e2e"
    raw["run"]["test"] = True
    raw["model"]["zero_init_last"] = False
    raw["model"]["adapter"] = adapter_cfg
    raw["training"]["max_epochs"] = 1
    raw["callbacks"]["checkpoint"]["save_last"] = True
    raw["callbacks"]["checkpoint"]["save_weights_only"] = False
    raw["callbacks"]["ema"] = {"_target_": "ema", "decay": 0.5}
    raw["export"] = {"onnx": {"_target_": "onnx", "verify": True}}
    config_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")

    # Snapshot initial resnet18 weights, BN stats, and adapter parameters under the same seed.
    config = load_config(config_path)
    torch.manual_seed(config.run.seed)
    init_backbone = timm.create_model(num_classes=0, **config.model.extra_kwargs())
    init_conv2 = init_backbone.get_parameter("layer1.0.conv2.weight").detach().clone()
    init_bn_mean = init_backbone.get_buffer("layer1.0.bn1.running_mean").detach().clone()

    import lightning

    from mlfw.pipeline.build import build_experiment

    lightning.seed_everything(config.run.seed, workers=True)
    init_built = build_experiment(config)
    init_adapter_params = {
        name: param.detach().clone()
        for name, param in init_built.training_module.named_parameters()
        if param.requires_grad and name.startswith("model.encoder.")
    }
    assert init_adapter_params

    result = run_experiment(config)
    assert result.best_checkpoint is not None and result.best_checkpoint.is_file()
    assert "onnx" in result.exported and result.exported["onnx"].is_file()

    # Checkpoint holds unmerged adapter tensors; adapter actually updated while base conv2 and BN stayed frozen.
    state = torch.load(result.best_checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    base_layer_keys = [key for key in state if ".base_layer." in key]
    assert base_layer_keys
    torch.testing.assert_close(state["model.encoder.layer1.0.conv2.base_layer.weight"], init_conv2)
    torch.testing.assert_close(state["model.encoder.layer1.0.bn1.running_mean"], init_bn_mean)
    max_adapter_delta = max(
        float((state[param_name] - init_tensor).abs().max().item())
        for param_name, init_tensor in init_adapter_params.items()
    )
    assert max_adapter_delta > 0.0, f"{name} adapter parameters did not update during training"

    # Exported ONNX graph has zero adapter weights (folded into native Conv2d layers).
    _assert_no_adapter_weights(result.exported["onnx"])

    # Standalone evaluate_checkpoint matches post-fit test metrics.
    eval_metrics = evaluate_checkpoint(config, checkpoint=result.best_checkpoint).metrics
    assert eval_metrics["test/loss"] == pytest.approx(result.metrics["test/loss"], abs=1e-5)

    # Standalone export_checkpoint merges the adapter cleanly into a separate output directory.
    standalone_dir = tmp_path / "standalone_export"
    manifest = export_checkpoint(config, checkpoint=result.best_checkpoint, output_dir=standalone_dir)
    assert len(manifest.artifacts) == 1
    _assert_no_adapter_weights(standalone_dir / manifest.artifacts[0].file)

    # Resume from last.ckpt succeeds for epoch 2.
    last_ckpt = Path(raw["callbacks"]["checkpoint"]["dirpath"]) / "last.ckpt"
    assert last_ckpt.is_file()
    resumed_cfg = config.model_copy(deep=True)
    resumed_cfg.run.resume = last_ckpt
    resumed_cfg.run.output_dir = tmp_path / "resumed"
    resumed_cfg.training.max_epochs = 2
    resumed_cfg.export = {}
    resumed_result = run_experiment(resumed_cfg)
    assert resumed_result.best_checkpoint is not None
