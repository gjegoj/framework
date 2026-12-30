"""Unit tests for training.channels_last across ImageModel, PEFT adapters, and standalone test build."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any

import pytest
import torch
from pydantic import ValidationError
from torch import Tensor, nn

from mlfw.config import ComponentConfig, TrainingConfig
from mlfw.core import ConfigError, InputInfo, Layout, Modality, TensorInfo
from mlfw.export import DeployableModel
from mlfw.models import (
    ImageModel,
    LinearHead,
    LoHaAdapter,
    LoKrAdapter,
    LoraAdapter,
    Model,
    OftAdapter,
    enable_channels_last,
)
from mlfw.pipeline.build import build_test
from unit.pipeline.test_build import VectorModel, _image_classification_config


class _RecordingImageModel(ImageModel):
    def __init__(self, *, channels: int = 3) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, 4, kernel_size=3, padding=1)
        self.deconv = nn.ConvTranspose2d(4, 2, kernel_size=2, stride=2)
        self.bn = nn.BatchNorm2d(4)
        self.seen: list[Tensor] = []

    @property
    def feature_info(self) -> dict[str, TensorInfo | None]:
        return {"pooled": TensorInfo(Layout.GLOBAL, 2)}

    def encode_images(self, images: Tensor) -> dict[str, Tensor]:
        self.seen.append(images)
        x = self.deconv(self.bn(self.conv(images)))
        return {"pooled": x.mean(dim=(2, 3))}


class _TinyConvModel(ImageModel):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            OrderedDict(
                [
                    ("conv1", nn.Conv2d(3, 8, kernel_size=3, padding=1)),
                    ("relu", nn.ReLU()),
                    ("conv2", nn.Conv2d(8, 8, kernel_size=3, padding=1)),
                ]
            )
        )

    @property
    def feature_info(self) -> dict[str, TensorInfo | None]:
        return {"pooled": TensorInfo(Layout.GLOBAL, 8)}

    def encode_images(self, images: Tensor) -> dict[str, Tensor]:
        return {"pooled": self.encoder(images).mean(dim=(2, 3))}


def test_training_config_channels_last_validation_and_trainer_kwargs() -> None:
    cfg = TrainingConfig(optimizer=ComponentConfig(target="AdamW", lr=1e-3))
    assert cfg.channels_last is False
    assert "channels_last" not in cfg.trainer_kwargs()

    enabled = TrainingConfig(optimizer=ComponentConfig(target="AdamW", lr=1e-3), channels_last=True)
    assert enabled.channels_last is True
    assert "channels_last" not in enabled.trainer_kwargs()

    with pytest.raises(ValidationError):
        TrainingConfig.model_validate({"optimizer": {"_target_": "AdamW", "lr": 1e-3}, "channels_last": "yes"})


def test_enable_channels_last_converts_conv_weights_is_read_only_and_rejects_non_image_model() -> None:
    model = _RecordingImageModel()
    model.add_head("label", "pooled", LinearHead(2, 2))
    assert model.channels_last is False
    with pytest.raises(AttributeError):
        model.channels_last = True  # type: ignore[misc]

    enable_channels_last(model)

    assert model.channels_last is True
    assert model.conv.weight.is_contiguous(memory_format=torch.channels_last)
    assert model.deconv.weight.is_contiguous(memory_format=torch.channels_last)
    assert model.bn.weight.is_contiguous()
    head = model.heads["label"]
    assert isinstance(head, LinearHead)
    assert head.fc.weight.is_contiguous()

    non_image: Model = VectorModel()
    with pytest.raises(ConfigError, match=r"training\.channels_last requires an ImageModel.*VectorModel"):
        enable_channels_last(non_image)


def test_image_model_channels_last_preserves_order_and_logits_across_input_modes() -> None:
    torch.manual_seed(0)
    batch_single = torch.randn(3, 3, 8, 8)
    single = _RecordingImageModel()
    single.add_head("label", "pooled", LinearHead(2, 2))
    single.eval()
    with torch.no_grad():
        ref_logits = single({"image": batch_single}).outputs["label"].clone()

    enable_channels_last(single)
    with torch.no_grad():
        cl_logits = single({"image": batch_single}).outputs["label"].clone()
    assert single.seen[-1].is_contiguous(memory_format=torch.channels_last)
    torch.testing.assert_close(cl_logits, ref_logits, atol=1e-5, rtol=1e-5)

    # DeployableModel calls forward_images -> encode_images, bypassing extract_features.
    deployable = DeployableModel(single, ["image"], ["label"])
    with torch.no_grad():
        export_logits = deployable(batch_single)
    assert single.seen[-1].is_contiguous(memory_format=torch.contiguous_format)
    torch.testing.assert_close(export_logits, ref_logits, atol=1e-5, rtol=1e-5)

    # Multiple named inputs (3 rows x 2 named streams)
    a, b = torch.randn(3, 3, 8, 8), torch.randn(3, 3, 8, 8)
    named = _RecordingImageModel()
    named.resolve_inputs({"a": InputInfo("a", Modality.IMAGE), "b": InputInfo("b", Modality.IMAGE)}, inputs=["a", "b"])
    named.add_head("label", "pooled", LinearHead(2, 2))
    enable_channels_last(named)
    named({"a": a, "b": b})
    assert named.seen[-1].is_contiguous(memory_format=torch.channels_last)
    torch.testing.assert_close(named.seen[-1], torch.stack((a, b), dim=1).flatten(0, 1))

    # Repeated views (3 rows x 2 views)
    x_views = torch.randn(3, 2, 3, 8, 8)
    views = _RecordingImageModel()
    views.resolve_inputs({"image": InputInfo("image", Modality.IMAGE)}, views=2)
    views.add_head("label", "pooled", LinearHead(2, 2))
    enable_channels_last(views)
    views({"image": x_views})
    assert views.seen[-1].is_contiguous(memory_format=torch.channels_last)
    torch.testing.assert_close(views.seen[-1], x_views.flatten(0, 1))


@pytest.mark.parametrize(
    ("adapter_cls", "kwargs"),
    [
        (LoraAdapter, {"target_modules": ["conv2"], "r": 4, "alpha": 8, "train_bn": False}),
        (
            LoraAdapter,
            {"target_modules": ["conv2"], "r": 4, "alpha": 8, "use_dora": True, "use_rslora": True, "train_bn": False},
        ),
        (OftAdapter, {"target_modules": ["conv2"], "oft_block_size": 8, "train_bn": False}),
        (LoHaAdapter, {"target_modules": ["conv2"], "r": 4, "alpha": 8, "train_bn": False}),
        (LoKrAdapter, {"target_modules": ["conv2"], "r": 4, "alpha": 8, "train_bn": False}),
    ],
    ids=["lora", "dora", "oft", "loha", "lokr"],
)
def test_enable_channels_last_skips_peft_tuner_layers_and_merges_cleanly(
    adapter_cls: type[Any], kwargs: dict[str, Any]
) -> None:
    pytest.importorskip("peft")
    torch.manual_seed(0)
    model = _TinyConvModel()
    model.add_head("label", "pooled", LinearHead(8, 2))
    adapter = adapter_cls(model, module="encoder", **kwargs)

    enable_channels_last(model)

    conv1 = model.encoder.get_submodule("conv1")
    assert isinstance(conv1, nn.Conv2d)
    assert conv1.weight.is_contiguous(memory_format=torch.channels_last)
    _assert_adapter_step_and_merge(model, adapter)


def test_oft_adapter_attached_after_enable_channels_last_normalizes_conv_weight() -> None:
    pytest.importorskip("peft")
    torch.manual_seed(0)
    model = _TinyConvModel()
    model.add_head("label", "pooled", LinearHead(8, 2))

    enable_channels_last(model)
    adapter = OftAdapter(model, module="encoder", target_modules=["conv2"], oft_block_size=8, train_bn=False)

    conv1 = model.encoder.get_submodule("conv1")
    assert isinstance(conv1, nn.Conv2d)
    assert conv1.weight.is_contiguous(memory_format=torch.channels_last)
    conv2: Any = model.encoder.get_submodule("conv2")
    base_conv2 = conv2.get_base_layer()
    assert isinstance(base_conv2, nn.Conv2d)
    assert base_conv2.weight.is_contiguous()
    _assert_adapter_step_and_merge(model, adapter)


def _assert_adapter_step_and_merge(model: _TinyConvModel, adapter: Any) -> None:
    x = {"image": torch.randn(2, 3, 8, 8)}
    optimizer = torch.optim.AdamW(adapter.trainable_parameters(), lr=1e-2)
    loss = model(x).outputs["label"].square().mean()
    loss.backward()
    grads = [p.grad for p in adapter.trainable_parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)
    optimizer.step()

    model.eval()
    with torch.no_grad():
        before = model(x).outputs["label"].clone()
        adapter.merge()
        after = model(x).outputs["label"].clone()
    torch.testing.assert_close(before, after, atol=1e-5, rtol=1e-5)


def test_build_test_wires_channels_last(tmp_path: Path) -> None:
    config = _image_classification_config(tmp_path)
    config.data.split = ComponentConfig(target="random", val_size=0.25, test_size=0.25, seed=0)
    config.transforms.test = config.transforms.val
    config.training.channels_last = True

    test_built = build_test(config)
    assert isinstance(test_built.model, ImageModel)
    assert test_built.model.channels_last is True
    test_conv = next(m for m in test_built.model.modules() if isinstance(m, nn.Conv2d))
    assert test_conv.weight.is_contiguous(memory_format=torch.channels_last)
