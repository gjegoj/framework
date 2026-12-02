"""Unit tests for AlbumentationsPipeline execution over `Sample`."""

import numpy as np
import pytest
import torch

from mlfw.config import ComponentConfig, instantiate
from mlfw.core import ConfigError, Sample, SampleTransform
from mlfw.transforms import AlbumentationsPipeline, transform_registry


def test_albumentations_pipeline_applies_nested_containers_and_multiple_masks() -> None:
    declarations = [
        ComponentConfig(
            target="Sequential",
            p=1.0,
            transforms=[
                {"_target_": "Resize", "height": 20, "width": 24},
                {"_target_": "Normalize", "mean": [0.5, 0.5, 0.5], "std": [0.25, 0.25, 0.25]},
            ],
        ),
        ComponentConfig(
            target="OneOf",
            p=0.5,
            transforms=[
                {"_target_": "HorizontalFlip", "p": 1.0},
                {"_target_": "VerticalFlip", "p": 1.0},
            ],
        ),
        ComponentConfig(target="ToTensorV2"),
    ]
    steps = [instantiate(cfg, transform_registry) for cfg in declarations]
    pipeline = AlbumentationsPipeline(steps, seed=42).bind("photo", ("seg", "vessel"))
    assert isinstance(pipeline, SampleTransform)

    out = pipeline(
        Sample(
            inputs={"photo": np.zeros((32, 32, 3), dtype=np.uint8)},
            targets={
                "seg": np.ones((32, 32), dtype=np.uint8),
                "vessel": np.zeros((32, 32), dtype=np.uint8),
                "label": "cat",
            },
            meta={"id": "s0"},
        ),
    )
    assert isinstance(out.inputs["photo"], torch.Tensor)
    assert out.inputs["photo"].shape == (3, 20, 24)
    assert out.targets["seg"].shape == (20, 24)
    assert out.targets["vessel"].shape == (20, 24)
    assert out.targets["label"] == "cat"
    assert out.meta == {"id": "s0"}


def test_albumentations_pipeline_transforms_image_and_masks_in_lockstep() -> None:
    steps = [
        instantiate(ComponentConfig(target="HorizontalFlip", p=1.0), transform_registry),
        instantiate(ComponentConfig(target="ToTensorV2"), transform_registry),
    ]
    pipeline = AlbumentationsPipeline(steps, image_key="image", mask_keys=("m1", "m2"))
    img = np.zeros((2, 4, 3), dtype=np.uint8)
    img[:, 0, :] = 255
    mask1 = np.zeros((2, 4), dtype=np.uint8)
    mask1[:, 0] = 1
    mask2 = np.zeros((2, 4), dtype=np.uint8)
    mask2[:, 0] = 2

    out = pipeline(Sample(inputs={"image": img}, targets={"m1": mask1, "m2": mask2}))
    assert isinstance(out.inputs["image"], torch.Tensor)
    assert out.inputs["image"][0, :, -1].tolist() == [255, 255]
    assert out.targets["m1"][:, -1].tolist() == [1, 1]
    assert out.targets["m2"][:, -1].tolist() == [2, 2]


def test_transform_instantiation_rejects_unknown_parameter() -> None:
    with pytest.raises(ConfigError, match="does not accept"):
        instantiate(ComponentConfig(target="Resize", bad_height_param=224, width=224), transform_registry)
