"""Model-family options travel unchanged from YAML to DINOv3 and the DPT decoder."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import segmentation_models_pytorch as smp
import torch
import yaml
from PIL import Image

from mlfw.config import load_config
from mlfw.pipeline.build import build_experiment

pytestmark = pytest.mark.e2e


def test_dinov3_dpt_uses_normalized_timm_stages(classification_config: Callable[[], Path]) -> None:
    path = classification_config()
    raw = yaml.safe_load(path.read_text())
    raw["vars"] = {"image_size": [224, 224]}
    options: dict[str, Any] = {
        "arch": "dpt",
        "encoder_name": "tu-vit_small_plus_patch16_dinov3.lvd1689m",
        "encoder_weights": None,
        "encoder_output_indices": [1, 4, 7, 11],
        "global_pool": "token",
        "dynamic_img_size": False,
        "img_size": "${vars.image_size}",
    }
    raw["model"] = {"_target_": "smp", **options}
    mask_path = path.with_name("mask.png")
    Image.new("L", (16, 16), color=1).save(mask_path)
    manifest_path = raw["data"]["source"]["path"]
    manifest = pd.read_csv(manifest_path)
    manifest["mask"] = str(mask_path)
    manifest.to_csv(manifest_path, index=False)
    for transform in raw["transforms"].values():
        transform["steps"].insert(0, {"_target_": "Resize", "height": 224, "width": 224})
    raw["tasks"] = {
        "parts": {
            "_target_": "segmentation",
            "target_encoder": {
                "_target_": "mask",
                "column": "mask",
                "classes": ["background", "head", "body"],
            },
        }
    }
    path.write_text(yaml.safe_dump(raw))
    experiment = build_experiment(load_config(path))
    model = experiment.training_module.model.eval()

    encoder: Any = model.get_submodule("encoder.model")
    assert encoder.dynamic_img_size is False
    assert encoder.global_pool == "token"
    assert encoder.patch_embed.img_size == (224, 224)

    native = smp.create_model(**{**options, "img_size": [224, 224]}, classes=3).eval()
    native.encoder.load_state_dict(model.get_submodule("encoder").state_dict())
    native.decoder.load_state_dict(model.get_submodule("decoder").state_dict())
    native.segmentation_head.load_state_dict(model.get_submodule("heads.parts").state_dict())
    image = experiment.data.example_inputs()["image"]
    with torch.inference_mode():
        stages, tokens = zip(
            *native.encoder.model.forward_intermediates(
                image, indices=[1, 4, 7, 11], norm=True, return_prefix_tokens=True, intermediates_only=True
            ),
            strict=True,
        )
        expected = native.segmentation_head(native.decoder(list(stages), list(tokens)))
        actual = model({"image": image}).outputs["parts"]
        assert actual.shape == (1, 3, 224, 224)
        torch.testing.assert_close(actual, expected)
