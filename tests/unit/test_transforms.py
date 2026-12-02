"""Unit tests for direct Albumentations instantiation (nested OneOf/Sequential) and pipeline metadata."""

import numpy as np
import pytest
import torch

from mlfw.config import ComponentConfig, instantiate
from mlfw.core import ConfigError, PreprocessInfo, SampleTransform
from mlfw.transforms import AlbumentationsPipeline, transform_registry


def test_native_albumentations_nested_containers_and_additional_targets() -> None:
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
    pipeline = AlbumentationsPipeline(steps, mask_keys=("pet_mask", "part_mask"), seed=42)
    assert isinstance(pipeline, SampleTransform)
    assert pipeline.preprocess_info() == PreprocessInfo(
        image_size=(20, 24),
        mean=(0.5, 0.5, 0.5),
        std=(0.25, 0.25, 0.25),
        channels=3,
    )

    out = pipeline(
        {
            "image": np.zeros((32, 32, 3), dtype=np.uint8),
            "pet_mask": np.ones((32, 32), dtype=np.uint8),
            "part_mask": np.zeros((32, 32), dtype=np.uint8),
        },
    )
    assert isinstance(out["image"], torch.Tensor)
    assert out["image"].shape == (3, 20, 24)
    assert out["pet_mask"].shape == (20, 24)
    assert out["part_mask"].shape == (20, 24)


def test_preprocess_info_scalar_normalize_and_pad_min_size() -> None:
    steps = [
        instantiate(ComponentConfig(target="PadIfNeeded", min_height=32, min_width=40), transform_registry),
        instantiate(ComponentConfig(target="Normalize", mean=0.5, std=0.5), transform_registry),
    ]
    pipeline = AlbumentationsPipeline(steps)
    assert pipeline.preprocess_info() == PreprocessInfo(
        image_size=(32, 40),
        mean=(0.5,),
        std=(0.5,),
        channels=None,
    )


def test_transform_instantiation_rejects_typo_parameter_upfront() -> None:
    with pytest.raises(ConfigError, match="does not accept"):
        instantiate(ComponentConfig(target="Resize", bad_height_param=224, width=224), transform_registry)
