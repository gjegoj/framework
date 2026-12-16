"""Library parity for framework image models."""

from pathlib import Path
from typing import Any

import pytest
import segmentation_models_pytorch as smp
import timm
import torch
from timm.models.mobilenetv3 import MobileNetV3

from mlfw.core import CATALOG, ConfigError, Layout
from mlfw.models import SmpModel


def test_mobilenet_uses_native_pre_logits_width_and_unpooled_features() -> None:
    torch.manual_seed(7)
    native = timm.create_model("mobilenetv3_small_100", num_classes=0).eval()
    assert isinstance(native, MobileNetV3)
    model = CATALOG.registry("models").get("timm")(model_name="mobilenetv3_small_100").eval()
    model.encoder.load_state_dict(native.state_dict())
    image = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        features = model.extract_features({"image": image, "caption": ["a", "b"]})
        torch.testing.assert_close(features["unpooled"], native.forward_features(image))
        torch.testing.assert_close(features["pooled"], native(image))
    assert model.feature_info["pooled"].channels == 1024
    assert model.feature_info["unpooled"].channels == 576


@pytest.mark.parametrize(
    ("arch", "options"),
    [
        *(
            (arch, {"encoder_name": "resnet18"})
            for arch in smp.MODEL_ARCHITECTURES_MAPPING
            if arch not in {"unet", "fpn", "dpt"}
        ),
        ("unet", {"encoder_name": "resnet18", "decoder_channels": (64, 32, 16, 8, 4)}),
        ("fpn", {"encoder_name": "resnet18", "upsampling": 2}),
        (
            "dpt",
            {
                "encoder_name": "tu-vit_tiny_patch16_224",
                "img_size": 64,
                "embed_dim": 96,
                "num_heads": 3,
                "decoder_fusion_channels": 16,
                "decoder_intermediate_channels": (8, 16, 32, 32),
            },
        ),
    ],
)
def test_smp_preserves_native_decoder_and_prediction(arch: str, options: dict[str, Any]) -> None:
    from mlfw.core import TensorInfo

    model = CATALOG.registry("models").get("smp")(arch=arch, encoder_weights=None, **options).eval()
    native = smp.create_model(arch, classes=3, encoder_weights=None, **options).eval()
    model.encoder.load_state_dict(native.encoder.state_dict())
    model.decoder.load_state_dict(native.decoder.state_dict())
    head = model.default_head("decoder", TensorInfo(Layout.SPATIAL, 3), model.feature_info["decoder"].channels).eval()
    head.load_state_dict(native.segmentation_head.state_dict())
    size = 256 if arch == "pan" else 64
    image = torch.randn(2, 3, size, size)
    with torch.no_grad():
        features = model.extract_features({"image": image})
        stages = native.encoder(image)
        last = stages[0][-1] if arch == "dpt" else stages[-1]
        torch.testing.assert_close(features["pooled"], last.mean(dim=(-2, -1)))
        torch.testing.assert_close(head(features["decoder"]), native(image))
    assert {name.split(".")[0] for name in model.state_dict()} == {"encoder", "decoder"}


def test_dinov3_dpt_uses_the_encoder_norm_for_pooled_and_decoder_features() -> None:
    model = SmpModel(
        "dpt",
        encoder_name="tu-vit_small_patch16_dinov3",
        img_size=64,
        embed_dim=96,
        num_heads=3,
        decoder_fusion_channels=16,
        decoder_intermediate_channels=(8, 16, 32, 32),
    ).eval()
    image = torch.randn(2, 3, 64, 64)
    vit = model.encoder.model
    with torch.no_grad():
        patches = vit.forward_features(image)[:, vit.num_prefix_tokens :]
    features = model.extract_features({"image": image})
    torch.testing.assert_close(features["pooled"], patches.mean(dim=1))
    assert {name.split(".")[0] for name in model.state_dict()} == {"encoder", "decoder"}
    features["decoder"].square().mean().backward()
    for parameter in (vit.norm.weight, vit.norm.bias):
        assert parameter.grad is not None and parameter.grad.abs().sum() > 0


@pytest.mark.parametrize(
    ("family", "options", "key"),
    [
        ("timm", {"model_name": "resnet18", "num_classes": 4}, "num_classes"),
        ("smp", {"arch": "unet", "classes": 4}, "classes"),
        ("smp", {"arch": "unet", "aux_params": {"classes": 2}}, "aux_params"),
        ("smp", {"arch": "unet", "activation": "softmax2d"}, "activation"),
    ],
)
def test_family_refuses_conflicting_prediction_options(family: str, options: dict[str, Any], key: str) -> None:
    with pytest.raises(ConfigError, match=key):
        CATALOG.registry("models").get(family)(**options)


def test_vit_declares_untyped_unpooled_matching_extract_features() -> None:
    from mlfw.models import Head

    class _TokenHead(Head):
        def __init__(self, in_features: int, out_features: int) -> None:
            super().__init__()
            self.linear = torch.nn.Linear(in_features, out_features)

        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            out: torch.Tensor = self.linear(inputs[:, 0])
            return out

    model = CATALOG.registry("models").get("timm")(model_name="vit_tiny_patch16_224", pretrained=False).eval()
    assert model.feature_info["unpooled"] is None
    assert model.feature_info["pooled"] is not None
    assert model.feature_info["pooled"].channels == 192
    image = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        extracted = model.extract_features({"image": image})
    assert set(extracted) == set(model.feature_info)
    assert extracted["unpooled"].ndim == 3

    model.add_head("cls", "unpooled", _TokenHead(192, 3), in_features=192)
    with torch.no_grad():
        output = model({"image": image})
    assert output.outputs["cls"].shape == (1, 3)


def test_swin_unpooled_converts_nhwc_to_nchw_and_keeps_native_pooled() -> None:
    from mlfw.core import TensorInfo

    torch.manual_seed(11)
    native: Any = timm.create_model("swin_tiny_patch4_window7_224", pretrained=False, num_classes=0).eval()
    model = CATALOG.registry("models").get("timm")(model_name="swin_tiny_patch4_window7_224", pretrained=False).eval()
    model.encoder.load_state_dict(native.state_dict())

    assert model.feature_info["unpooled"] == TensorInfo(Layout.SPATIAL, 768)
    assert model.feature_info["pooled"] == TensorInfo(Layout.GLOBAL, 768)

    image = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        extracted = model.extract_features({"image": image})
        torch.testing.assert_close(extracted["unpooled"], native.forward_features(image).permute(0, 3, 1, 2))
        torch.testing.assert_close(extracted["pooled"], native(image))
    assert extracted["unpooled"].shape == (1, 768, 7, 7)


def test_timm_checkpoint_path_loads_native_and_lightning_weights(tmp_path: Path) -> None:
    torch.manual_seed(17)
    native: Any = timm.create_model("resnet18", pretrained=False, num_classes=10).eval()
    native_path = tmp_path / "timm_resnet18.pt"
    torch.save(native.state_dict(), native_path)

    loaded = CATALOG.registry("models").get("timm")(model_name="resnet18", checkpoint_path=native_path).eval()
    image = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        expected = native.forward_head(native.forward_features(image), pre_logits=True)
        torch.testing.assert_close(loaded.extract_features({"image": image})["pooled"], expected)

    lightning_path = tmp_path / "lightning.ckpt"
    lightning_state = {
        **{f"model.{k}": v for k, v in loaded.state_dict().items()},
        "model.heads.label.fc.weight": torch.zeros(3, 512),
        "tasks.label.loss.weight": torch.ones(3),
    }
    torch.save({"state_dict": lightning_state}, lightning_path)
    from_ckpt = CATALOG.registry("models").get("timm")(model_name="resnet18", checkpoint_path=lightning_path).eval()
    with torch.no_grad():
        torch.testing.assert_close(from_ckpt.extract_features({"image": image})["pooled"], expected)


def test_smp_checkpoint_path_loads_native_and_lightning_weights(tmp_path: Path) -> None:
    torch.manual_seed(23)
    native = smp.create_model("unet", encoder_name="resnet18", encoder_weights=None, classes=4).eval()
    native_path = tmp_path / "smp_unet.pt"
    torch.save(native.state_dict(), native_path)

    loaded = (
        CATALOG.registry("models").get("smp")(arch="unet", encoder_name="resnet18", checkpoint_path=native_path).eval()
    )
    image = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        expected_decoder = native.decoder(native.encoder(image))
        torch.testing.assert_close(loaded.extract_features({"image": image})["decoder"], expected_decoder)

    lightning_path = tmp_path / "smp_lightning.ckpt"
    lightning_state = {
        **{f"model.{k}": v for k, v in loaded.state_dict().items()},
        "model.heads.mask.0.weight": torch.zeros(4, 16, 3, 3),
        "model.projection.fc.weight": torch.zeros(64, 512),
    }
    torch.save({"state_dict": lightning_state}, lightning_path)
    from_ckpt = (
        CATALOG.registry("models")
        .get("smp")(arch="unet", encoder_name="resnet18", checkpoint_path=lightning_path)
        .eval()
    )
    with torch.no_grad():
        torch.testing.assert_close(from_ckpt.extract_features({"image": image})["decoder"], expected_decoder)


def test_checkpoint_path_rejects_invalid_mismatched_and_conflicting_configs(tmp_path: Path) -> None:
    timm_factory = CATALOG.registry("models").get("timm")
    smp_factory = CATALOG.registry("models").get("smp")

    missing = tmp_path / "does_not_exist.pt"
    with pytest.raises(ConfigError, match="not found"):
        timm_factory(model_name="resnet18", checkpoint_path=missing)

    with pytest.raises(ConfigError, match="not both"):
        timm_factory(model_name="resnet18", pretrained=True, checkpoint_path=missing)
    with pytest.raises(ConfigError, match="not both"):
        smp_factory(arch="unet", encoder_weights="imagenet", checkpoint_path=missing)

    wrong_arch_path = tmp_path / "resnet34.pt"
    torch.save(timm.create_model("resnet34", pretrained=False, num_classes=0).state_dict(), wrong_arch_path)
    with pytest.raises(ConfigError, match="unexpected"):
        timm_factory(model_name="resnet18", checkpoint_path=wrong_arch_path)

    wrong_shape_path = tmp_path / "gray_resnet18.pt"
    torch.save(
        timm.create_model("resnet18", pretrained=False, num_classes=0, in_chans=1).state_dict(),
        wrong_shape_path,
    )
    with pytest.raises(ConfigError, match="incompatible tensor shapes"):
        timm_factory(model_name="resnet18", checkpoint_path=wrong_shape_path)


def test_weights_loader_handles_composite_timm_head_and_nested_encoder_prefix(tmp_path: Path) -> None:
    from torch import nn

    from mlfw.models.weights import load_backbone_weights

    # Native timm model whose num_classes=0 drops both head.bn and head.linear.
    torch.manual_seed(31)
    native: Any = timm.create_model("efficientvit_m0", pretrained=False, num_classes=10).eval()
    native_path = tmp_path / "efficientvit_m0.pt"
    torch.save(native.state_dict(), native_path)
    loaded = CATALOG.registry("models").get("timm")(model_name="efficientvit_m0", checkpoint_path=native_path).eval()
    image = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        expected = native.forward_head(native.forward_features(image), pre_logits=True)
        torch.testing.assert_close(loaded.extract_features({"image": image})["pooled"], expected)

    # Backbone that itself owns an `encoder` submodule round-trips through `encoder.` wrapper prefix.
    class _NestedEncoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = nn.Linear(4, 2)

    source = _NestedEncoder()
    wrapped_path = tmp_path / "nested.pt"
    torch.save({f"encoder.{k}": v for k, v in source.state_dict().items()}, wrapped_path)

    target = _NestedEncoder()
    with torch.no_grad():
        target.encoder.weight.zero_()
    load_backbone_weights(target, wrapped_path, strip_prefixes=("encoder.",))
    torch.testing.assert_close(target.encoder.weight, source.encoder.weight)
