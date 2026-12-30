"""Unit tests for PEFT-backed model adapters (`LoraAdapter`)."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Mapping
from typing import Any, cast

import pytest
import torch
from torch import Tensor, nn

from mlfw.core import ConfigError, InputInfo, Layout, TensorInfo
from mlfw.models import LoHaAdapter, LoKrAdapter, LoraAdapter, Model, OftAdapter


class _Block(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        qkv = self.qkv(x)
        return cast(Tensor, self.proj(qkv[:, : x.shape[-1]]))


class _ToyEncoder(nn.Module):
    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_Block(dim), _Block(dim)])
        self.conv1 = nn.Sequential(nn.Conv2d(3, dim, kernel_size=1, bias=False), nn.BatchNorm2d(dim))
        self.conv2 = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(dim)
        self.norm = nn.LayerNorm(dim)
        self.register_buffer("buf", torch.ones(1))

    def forward(self, x: Tensor) -> Tensor:
        out = self.bn2(self.conv2(self.conv1(x))).mean(dim=(2, 3))
        for block in self.blocks:
            out = block(out)
        return cast(Tensor, self.norm(out))


class _ToyModel(Model):
    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.encoder = _ToyEncoder(dim)

    @property
    def feature_info(self) -> Mapping[str, TensorInfo | None]:
        return {"pooled": TensorInfo(Layout.GLOBAL, 8)}

    def extract_features(self, inputs: Mapping[str, Any]) -> dict[str, Tensor]:
        return {"pooled": self.encoder(inputs["image"])}

    def resolve_inputs(self, available_inputs: Mapping[str, InputInfo], inputs: Any = None) -> None:
        del available_inputs, inputs


def test_importing_mlfw_models_does_not_import_peft() -> None:
    proc = subprocess.run(
        [sys.executable, "-c", "import sys, mlfw.models; assert 'peft' not in sys.modules"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize(
    "kwargs",
    [
        {"target_modules": ["qkv"], "module": " "},
        {"target_modules": ["qkv"], "train_bn": "false"},
        {"target_modules": ""},
        {"target_modules": []},
        {"target_modules": ["  "]},
        {"target_modules": 123},
        {"target_modules": ["qkv"], "r": 0},
        {"target_modules": ["qkv"], "r": True},
        {"target_modules": ["qkv"], "alpha": 0},
        {"target_modules": ["qkv"], "alpha": float("inf")},
        {"target_modules": ["qkv"], "dropout": -0.1},
        {"target_modules": ["qkv"], "dropout": 1.0},
        {"target_modules": ["qkv"], "bias": "invalid"},
        {"target_modules": ["qkv"], "use_rslora": 1},
        {"target_modules": ["qkv"], "use_dora": "yes"},
        {"target_modules": ["qkv"], "modules_to_save": "norm"},
        {"target_modules": ["qkv"], "modules_to_save": []},
    ],
)
def test_lora_adapter_rejects_invalid_arguments(kwargs: dict[str, Any]) -> None:
    model = _ToyModel()
    with pytest.raises(ConfigError):
        LoraAdapter(model, **kwargs)


def test_lora_adapter_reports_available_modules_and_candidates() -> None:
    pytest.importorskip("peft")
    model = _ToyModel()
    with pytest.raises(ConfigError, match=r"unknown module path 'missing'.*\['heads', 'encoder'\]"):
        LoraAdapter(model, module="missing", target_modules=["qkv"])

    with pytest.raises(ConfigError, match=r"Adaptable leaf modules:.*'conv2'.*'proj'.*'qkv'"):
        LoraAdapter(model, module="encoder", target_modules=["does_not_exist"])


def test_lora_adapter_supports_suffix_list_zero_init_and_idempotent_merge() -> None:
    pytest.importorskip("peft")
    torch.manual_seed(0)
    model = _ToyModel().eval()
    orig_keys = set(model.state_dict())
    x = torch.randn(2, 3, 4, 4)
    with torch.no_grad():
        base_out = model.extract_features({"image": x})["pooled"]

    adapter = LoraAdapter(model, target_modules=["qkv", "proj", "conv2"], r=4, alpha=8, train_bn=False)
    # Zero-initialized LoRA B leaves output identical to the base model.
    with torch.no_grad():
        adapted_zero_out = model.extract_features({"image": x})["pooled"]
    torch.testing.assert_close(adapted_zero_out, base_out, atol=1e-6, rtol=1e-5)

    trainable_names = [name for name, param in model.encoder.named_parameters() if param.requires_grad]
    assert trainable_names
    assert all("lora_" in name for name in trainable_names)
    assert not model.encoder.bn2.weight.requires_grad

    # Perturb LoRA B so delta is non-zero, then verify merge parity & idempotency.
    for name, param in model.encoder.named_parameters():
        if "lora_B" in name:
            nn.init.normal_(param, std=0.05)
    with torch.no_grad():
        before_merge = model.extract_features({"image": x})["pooled"]
    assert not torch.allclose(before_merge, base_out)

    adapter.merge()
    assert adapter.merged is True
    assert set(model.state_dict()) == orig_keys
    with torch.no_grad():
        after_merge = model.extract_features({"image": x})["pooled"]
    torch.testing.assert_close(after_merge, before_merge, atol=1e-5, rtol=1e-5)

    # Second merge is a no-op.
    adapter.merge()
    with torch.no_grad():
        after_second_merge = model.extract_features({"image": x})["pooled"]
    torch.testing.assert_close(after_second_merge, after_merge)


def test_lora_adapter_supports_regex_dora_rslora_modules_to_save_and_train_bn() -> None:
    pytest.importorskip("peft")
    torch.manual_seed(1)
    model = _ToyModel().eval()
    orig_keys = set(model.state_dict())
    x = torch.randn(2, 3, 4, 4)

    adapter = LoraAdapter(
        model,
        target_modules=r"blocks\.1\.(qkv|proj)",
        r=4,
        alpha=8,
        use_rslora=True,
        use_dora=True,
        modules_to_save=["norm"],
        train_bn=True,
    )
    trainable = [name for name, param in model.encoder.named_parameters() if param.requires_grad]
    assert any("blocks.1.qkv.lora_" in name for name in trainable)
    assert not any("blocks.0." in name for name in trainable)
    assert any("norm." in name for name in trainable)
    assert model.encoder.bn2.weight.requires_grad is True
    assert model.encoder.bn2.bias.requires_grad is True

    for name, param in model.encoder.named_parameters():
        if "lora_B" in name:
            nn.init.normal_(param, std=0.05)
    with torch.no_grad():
        before_merge = model.extract_features({"image": x})["pooled"]

    adapter.merge()
    assert set(model.state_dict()) == orig_keys
    with torch.no_grad():
        after_merge = model.extract_features({"image": x})["pooled"]
    torch.testing.assert_close(after_merge, before_merge, atol=1e-5, rtol=1e-5)


def test_feature_hooks_survive_lora_attach_and_merge() -> None:
    pytest.importorskip("peft")
    torch.manual_seed(2)
    model = _ToyModel().eval()
    model.configure_features({"b0_proj": "encoder.blocks.0.proj"})
    x = torch.randn(2, 3, 4, 4)
    with torch.no_grad():
        orig_hook = model.forward_features({"image": x})["b0_proj"]

    adapter = LoraAdapter(model, target_modules=["proj"], r=4, alpha=8)
    model.refresh_feature_hooks()
    for name, param in model.encoder.named_parameters():
        if "lora_B" in name:
            nn.init.normal_(param, std=0.1)
    with torch.no_grad():
        adapted_hook = model.forward_features({"image": x})["b0_proj"]
    assert not torch.allclose(adapted_hook, orig_hook)

    adapter.merge()
    model.refresh_feature_hooks()
    with torch.no_grad():
        merged_hook = model.forward_features({"image": x})["b0_proj"]
    torch.testing.assert_close(merged_hook, adapted_hook, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    ("adapter_cls", "kwargs"),
    [
        (OftAdapter, {"target_modules": ["qkv", "proj", "conv2"], "oft_block_size": 4}),
        (LoHaAdapter, {"target_modules": ["qkv", "proj", "conv2"], "r": 4, "alpha": 8}),
        (LoKrAdapter, {"target_modules": ["qkv", "proj", "conv2"], "r": 4, "alpha": 8}),
    ],
)
def test_oft_loha_lokr_freeze_bn_merge_and_preserve_hooks(adapter_cls: type[Any], kwargs: dict[str, Any]) -> None:
    pytest.importorskip("peft")
    torch.manual_seed(3)
    model = _ToyModel().eval()
    model.configure_features({"b0_proj": "encoder.blocks.0.proj"})
    orig_keys = set(model.state_dict())
    x = torch.randn(2, 3, 4, 4)

    adapter = adapter_cls(model, train_bn=False, **kwargs)
    model.refresh_feature_hooks()
    assert not model.encoder.bn2.training
    assert not model.encoder.bn2.weight.requires_grad

    for param in adapter.trainable_parameters():
        nn.init.normal_(param, std=0.02)

    with torch.no_grad():
        before_out = model.forward_features({"image": x})
    adapter.merge()
    model.refresh_feature_hooks()
    assert adapter.merged is True
    assert set(model.state_dict()) == orig_keys
    with torch.no_grad():
        after_out = model.forward_features({"image": x})
    torch.testing.assert_close(after_out["pooled"], before_out["pooled"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(after_out["b0_proj"], before_out["b0_proj"], atol=1e-5, rtol=1e-5)
    # Second merge is a no-op.
    adapter.merge()


def test_oft_loha_lokr_validation_and_cli_discovery() -> None:
    from typer.testing import CliRunner

    from mlfw.cli import app

    model = _ToyModel()
    with pytest.raises(ConfigError, match="not both"):
        OftAdapter(model, target_modules=["qkv"], oft_block_size=4, r=2)
    with pytest.raises(ConfigError, match="not both"):
        OftAdapter(model, target_modules=["qkv"], oft_block_size=0, r=0)
    with pytest.raises(ConfigError, match=r"OftAdapter\.bias"):
        OftAdapter(model, target_modules=["qkv"], bias="invalid")  # type: ignore[arg-type]
    with pytest.raises(ConfigError, match=r"OftAdapter\.eps"):
        OftAdapter(model, target_modules=["qkv"], eps=0.0)
    with pytest.raises(ConfigError, match=r"LoKrAdapter\.decompose_factor"):
        LoKrAdapter(model, target_modules=["qkv"], decompose_factor=1)

    runner = CliRunner()
    listed = runner.invoke(app, ["list", "adapters"])
    assert listed.exit_code == 0
    for name in ("lora", "oft", "loha", "lokr"):
        assert name in listed.stdout
    inspected = runner.invoke(app, ["inspect", "adapters", "oft"], env={"COLUMNS": "140"})
    assert inspected.exit_code == 0
    assert "oft_block_size" in inspected.stdout
    assert "use_cayley_neumann" in inspected.stdout
    assert "module_dropout" not in inspected.stdout


def test_adapter_validation_bn_and_eval_mode() -> None:
    pytest.importorskip("peft")
    # Invalid regex surfaces ConfigError naming target_modules.
    with pytest.raises(ConfigError, match=r"LoraAdapter\.target_modules: invalid regex"):
        LoraAdapter(_ToyModel(), target_modules="[")

    # Unmatched entries in target_modules list or modules_to_save raise ConfigError.
    with pytest.raises(ConfigError, match=r"target_modules entries \['prjo'\]"):
        LoraAdapter(_ToyModel(), target_modules=["qkv", "prjo"])
    with pytest.raises(ConfigError, match=r"modules_to_save entries \['missing_norm'\]"):
        LoraAdapter(_ToyModel(), target_modules=["qkv"], modules_to_save=["missing_norm"])

    # bias='all' with train_bn=False still keeps BatchNorm running stats frozen in eval().
    bias_model = _ToyModel()
    LoraAdapter(bias_model, target_modules=["qkv"], bias="all", train_bn=False)
    assert not bias_model.encoder.bn2.training
    assert bias_model.encoder.bn2.num_batches_tracked is not None
    before_tracked = int(bias_model.encoder.bn2.num_batches_tracked.item())
    _ = bias_model.extract_features({"image": torch.randn(2, 3, 4, 4)})
    assert int(bias_model.encoder.bn2.num_batches_tracked.item()) == before_tracked

    # train_bn=True with modules_to_save containing a BN keeps PEFT's original_module frozen.
    saved_bn_model = _ToyModel()
    LoraAdapter(saved_bn_model, target_modules=["qkv"], modules_to_save=["bn2"], train_bn=True)
    orig_bn = saved_bn_model.get_submodule("encoder.bn2.original_module")
    active_bn = saved_bn_model.get_submodule("encoder.bn2.modules_to_save.default")
    assert all(not p.requires_grad for p in orig_bn.parameters())
    assert all(p.requires_grad for p in active_bn.parameters())

    # OftAdapter rejects zero-element parameterization and removed dead module_dropout.
    with pytest.raises(ConfigError, match="produced no trainable parameters"):
        OftAdapter(_ToyModel(), target_modules=["qkv"], oft_block_size=1)
    with pytest.raises(TypeError, match="module_dropout"):
        OftAdapter(_ToyModel(), target_modules=["qkv"], module_dropout=0.5)  # type: ignore[call-arg]

    # LoHaAdapter removed rank_dropout (PEFT 0.22.0 NaN bug).
    with pytest.raises(TypeError, match="rank_dropout"):
        LoHaAdapter(_ToyModel(), target_modules=["qkv"], rank_dropout=0.5)  # type: ignore[call-arg]

    # Attaching an adapter to an eval() model preserves eval() mode on new dropout layers.
    eval_model = _ToyModel().eval()
    LoraAdapter(eval_model, target_modules=["qkv"], r=4, alpha=8, dropout=0.5)
    for name, param in eval_model.encoder.named_parameters():
        if "lora_B" in name:
            nn.init.normal_(param, std=0.1)
    x = torch.randn(2, 3, 4, 4)
    with torch.no_grad():
        out1 = eval_model.extract_features({"image": x})["pooled"]
        out2 = eval_model.extract_features({"image": x})["pooled"]
    torch.testing.assert_close(out1, out2)


def test_adapter_hooks_grouped_conv_and_subclass() -> None:
    pytest.importorskip("peft")
    from mlfw.models import Adapter, LinearHead

    # Grouped Conv2d: LoRA fails validate_mergeable(); OFT fails immediately on attach.
    class _GroupedModel(Model):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = nn.Sequential(nn.Conv2d(16, 16, 3, padding=1, groups=4))

        @property
        def feature_info(self) -> Mapping[str, TensorInfo | None]:
            return {"pooled": TensorInfo(Layout.GLOBAL, 16)}

        def extract_features(self, inputs: Mapping[str, Any]) -> dict[str, Tensor]:
            return {"pooled": self.encoder(inputs["image"]).mean(dim=(2, 3))}

    grouped_lora = LoraAdapter(_GroupedModel(), target_modules=["0"], r=4, alpha=8)
    with pytest.raises(ConfigError, match="cannot merge grouped convolution"):
        grouped_lora.validate_mergeable()
    with pytest.raises(ConfigError, match="groups > 1"):
        OftAdapter(_GroupedModel(), target_modules=["0"], oft_block_size=4)

    # refresh_feature_hooks() re-attaches head feature hooks even when model has no _model_hooks.
    head_model = _ToyModel().eval()
    head_model.add_head("cls", "pooled", LinearHead(8, 3), features={"score": "fc"})
    LoraAdapter(head_model, module="heads.cls", target_modules=["fc"], r=2, alpha=4)
    head_model.refresh_feature_hooks()
    for name, param in head_model.heads["cls"].named_parameters():
        if "lora_B" in name:
            nn.init.normal_(param, std=0.1)
    x = torch.randn(2, 3, 4, 4)
    with torch.no_grad():
        model_out = head_model({"image": x})
    torch.testing.assert_close(model_out.head_features["cls"]["score"], model_out.outputs["cls"])

    # Custom Adapter subclass inherits working trainable_parameters() without touching private fields.
    class _CustomAdapter(Adapter):
        def merge(self) -> None:
            self._merged = True

    custom_model = _ToyModel()
    custom_adapter = _CustomAdapter(custom_model, module="encoder")
    assert custom_adapter.trainable_parameters() == tuple(
        p for p in custom_model.encoder.parameters() if p.requires_grad
    )


def test_missing_peft_reports_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "peft", None)
    with pytest.raises(ConfigError, match=r"mlfw\[peft\]"):
        LoraAdapter(_ToyModel(), target_modules=["qkv"], r=4, alpha=8)
