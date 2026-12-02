"""Unit tests for AlbumentationsPipeline execution and PreprocessInfo extraction."""

import numpy as np
import pytest
import torch

from mlfw.config import ComponentConfig, instantiate
from mlfw.core import ConfigError, PreprocessInfo, SampleTransform
from mlfw.transforms import AlbumentationsPipeline, extract_preprocess_info, transform_registry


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
    pipeline = AlbumentationsPipeline(steps, seed=42)
    assert isinstance(pipeline, SampleTransform)

    out = pipeline(
        {
            "image": np.zeros((32, 32, 3), dtype=np.uint8),
            "masks": [
                np.ones((32, 32), dtype=np.uint8),
                np.zeros((32, 32), dtype=np.uint8),
            ],
        },
    )
    assert isinstance(out["image"], torch.Tensor)
    assert out["image"].shape == (3, 20, 24)
    assert out["masks"][0].shape == (20, 24)
    assert out["masks"][1].shape == (20, 24)


def test_albumentations_pipeline_transforms_canonical_masks_list_and_tensors() -> None:
    steps = [
        instantiate(ComponentConfig(target="HorizontalFlip", p=1.0), transform_registry),
        instantiate(ComponentConfig(target="ToTensorV2"), transform_registry),
    ]
    pipeline = AlbumentationsPipeline(steps)
    img = np.zeros((2, 4, 3), dtype=np.uint8)
    img[:, 0, :] = 255
    mask1 = np.zeros((2, 4), dtype=np.uint8)
    mask1[:, 0] = 1
    mask2 = np.zeros((2, 4), dtype=np.uint8)
    mask2[:, 0] = 2

    out = pipeline({"image": img, "masks": [mask1, mask2]})
    assert isinstance(out["image"], torch.Tensor)
    assert out["image"][0, :, -1].tolist() == [255, 255]
    assert len(out["masks"]) == 2
    assert out["masks"][0][:, -1].tolist() == [1, 1]
    assert out["masks"][1][:, -1].tolist() == [2, 2]


@pytest.mark.parametrize(
    ("declarations", "expected_info"),
    [
        (
            [
                ComponentConfig(
                    target="Sequential",
                    p=1.0,
                    transforms=[
                        {"_target_": "Resize", "height": 20, "width": 24},
                        {"_target_": "Normalize", "mean": [0.5, 0.5, 0.5], "std": [0.25, 0.25, 0.25]},
                    ],
                ),
            ],
            PreprocessInfo(image_size=(20, 24), mean=(0.5, 0.5, 0.5), std=(0.25, 0.25, 0.25), channels=3),
        ),
        (
            [
                ComponentConfig(target="PadIfNeeded", min_height=32, min_width=40),
                ComponentConfig(target="Normalize", mean=0.5, std=0.5),
            ],
            PreprocessInfo(image_size=None, mean=(0.5,), std=(0.5,), channels=None),
        ),
        (
            [
                ComponentConfig(target="OneOf", p=0.5, transforms=[{"_target_": "Resize", "height": 28, "width": 28}]),
            ],
            PreprocessInfo(image_size=None, mean=None, std=None, channels=None),
        ),
        (
            [ComponentConfig(target="Resize", height=28, width=28, p=0.5)],
            PreprocessInfo(image_size=None, mean=None, std=None, channels=None),
        ),
        (
            [
                ComponentConfig(target="Resize", height=28, width=28),
                ComponentConfig(target="PadIfNeeded", min_height=32, min_width=40),
            ],
            PreprocessInfo(image_size=None, mean=None, std=None, channels=None),
        ),
        (
            [
                ComponentConfig(
                    target="Compose",
                    p=0.5,
                    transforms=[{"_target_": "Resize", "height": 28, "width": 28}],
                ),
            ],
            PreprocessInfo(image_size=None, mean=None, std=None, channels=None),
        ),
        (
            [
                ComponentConfig(target="Resize", height=20, width=20),
                ComponentConfig(
                    target="OneOf",
                    p=1.0,
                    transforms=[
                        {"_target_": "Resize", "height": 28, "width": 28},
                        {"_target_": "Resize", "height": 32, "width": 32},
                    ],
                ),
            ],
            PreprocessInfo(image_size=None, mean=None, std=None, channels=None),
        ),
        (
            [
                ComponentConfig(target="Resize", height=20, width=20),
                ComponentConfig(
                    target="Sequential",
                    p=0.5,
                    transforms=[{"_target_": "Resize", "height": 28, "width": 28}],
                ),
            ],
            PreprocessInfo(image_size=None, mean=None, std=None, channels=None),
        ),
        (
            [
                ComponentConfig(target="Resize", height=20, width=20),
                ComponentConfig(
                    target="OneOf",
                    p=1.0,
                    transforms=[
                        {
                            "_target_": "Sequential",
                            "p": 1.0,
                            "transforms": [{"_target_": "Resize", "height": 28, "width": 28}],
                        },
                        {"_target_": "HorizontalFlip"},
                    ],
                ),
            ],
            PreprocessInfo(image_size=None, mean=None, std=None, channels=None),
        ),
    ],
)
def test_extract_preprocess_info_variants(
    declarations: list[ComponentConfig],
    expected_info: PreprocessInfo,
) -> None:
    steps = [instantiate(cfg, transform_registry) for cfg in declarations]
    assert extract_preprocess_info(steps) == expected_info


def test_transform_instantiation_rejects_unknown_parameter() -> None:
    with pytest.raises(ConfigError, match="does not accept"):
        instantiate(ComponentConfig(target="Resize", bad_height_param=224, width=224), transform_registry)
