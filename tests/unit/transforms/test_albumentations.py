"""Unit tests for AlbumentationsPipeline execution over `Sample`."""

from dataclasses import replace

import albumentations
import numpy as np
import pandas as pd
import pytest
import torch
from albumentations.core.type_definitions import Targets

from mlfw.config import ComponentConfig, instantiate
from mlfw.core import ConfigError, DataError, ImageTransformPipeline, Sample, SampleTransform
from mlfw.transforms import AlbumentationsPipeline, Rotate90WithTarget, transform_registry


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
    raw_pipeline = AlbumentationsPipeline(steps, seed=42)
    assert isinstance(raw_pipeline, ImageTransformPipeline)
    pipeline = raw_pipeline.resolve_targets(("photo",), {"photo": ("seg", "vessel")})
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
    pipeline = AlbumentationsPipeline(steps, inputs="image", masks=("m1", "m2"))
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

    # Partial masks (only second mask present) still bind cleanly to canonical 'mask'.
    partial = pipeline(Sample(inputs={"image": img}, targets={"m2": mask2}))
    assert partial.targets["m2"][:, -1].tolist() == [2, 2]
    assert "m1" not in partial.targets


def test_transform_instantiation_rejects_unknown_parameter() -> None:
    with pytest.raises(ConfigError, match="does not accept"):
        instantiate(ComponentConfig(target="Resize", bad_height_param=224, width=224), transform_registry)


def test_albumentations_pipeline_instantiates_recursively_from_registry() -> None:
    cfg = ComponentConfig(
        target="albumentations",
        steps=[
            {"_target_": "Resize", "height": 12, "width": 16},
            {"_target_": "ToTensorV2"},
        ],
    )
    pipeline = instantiate(cfg, transform_registry)
    assert isinstance(pipeline, AlbumentationsPipeline)
    assert "seed" not in pipeline.compose_kwargs

    out = pipeline(Sample(inputs={"image": np.zeros((20, 20, 3), dtype=np.uint8)}))
    assert isinstance(out.inputs["image"], torch.Tensor)
    assert out.inputs["image"].shape == (3, 12, 16)


def test_albumentations_pipeline_transforms_multiple_images_and_masks_in_lockstep() -> None:
    cfg = ComponentConfig(
        target="albumentations",
        inputs=["before", "after"],
        steps=[
            {"_target_": "HorizontalFlip", "p": 1.0},
            {"_target_": "ToTensorV2"},
        ],
    )
    pipeline = instantiate(cfg, transform_registry).resolve_targets(("before", "after"), {"before": ("change",)})

    before = np.zeros((2, 4, 3), dtype=np.uint8)
    before[:, 0, :] = 100
    after = np.zeros((2, 4, 3), dtype=np.uint8)
    after[:, 0, :] = 200
    mask = np.zeros((2, 4), dtype=np.uint8)
    mask[:, 0] = 1

    out = pipeline(Sample(inputs={"before": before, "after": after, "caption": "keep"}, targets={"change": mask}))
    assert out.inputs["before"][0, :, -1].tolist() == [100, 100]
    assert out.inputs["after"][0, :, -1].tolist() == [200, 200]
    assert out.inputs["caption"] == "keep"
    assert out.targets["change"][:, -1].tolist() == [1, 1]


def test_albumentations_pipeline_rejects_empty_duplicate_and_unknown_inputs() -> None:
    steps = [instantiate(ComponentConfig(target="ToTensorV2"), transform_registry)]
    with pytest.raises(ConfigError, match="cannot be empty"):
        AlbumentationsPipeline(steps, inputs=[])
    with pytest.raises(ConfigError, match="cannot be empty"):
        AlbumentationsPipeline(steps, inputs="   ")
    with pytest.raises(ConfigError, match="cannot be empty"):
        AlbumentationsPipeline(steps, inputs=[""])
    with pytest.raises(ConfigError, match="expected string name"):
        AlbumentationsPipeline(steps, inputs=b"image")  # type: ignore[arg-type]
    with pytest.raises(ConfigError, match="duplicate"):
        AlbumentationsPipeline(steps, inputs=["a", "a"])
    with pytest.raises(ConfigError, match="cannot be empty"):
        AlbumentationsPipeline(steps, masks="   ")
    with pytest.raises(ConfigError, match="duplicate"):
        AlbumentationsPipeline(steps, aux_masks=["roi", "roi"])
    with pytest.raises(ConfigError, match="expected string name"):
        AlbumentationsPipeline(steps, masks=b"seg")  # type: ignore[arg-type]

    string_masks = AlbumentationsPipeline(steps, inputs="image", masks="seg", aux_masks="roi")
    assert string_masks.masks == ("seg",)
    assert string_masks.aux_masks == ("roi",)
    with pytest.raises(ConfigError, match="at least one image input"):
        AlbumentationsPipeline(steps).resolve_targets(())
    with pytest.raises(ConfigError, match="unknown or non-image"):
        AlbumentationsPipeline(steps, inputs=["missing"]).resolve_targets(("image",))


def test_albumentations_pipeline_raises_on_missing_declared_input_and_skips_absent_masks() -> None:
    steps = [instantiate(ComponentConfig(target="ToTensorV2"), transform_registry)]
    pipeline = AlbumentationsPipeline(steps, inputs=["before", "after"], masks=("seg",))

    with pytest.raises(DataError, match="missing input 'before'"):
        pipeline(Sample(inputs={"other": np.zeros((4, 4, 3), dtype=np.uint8)}))
    with pytest.raises(DataError, match="missing input 'after'"):
        pipeline(Sample(inputs={"before": np.zeros((4, 4, 3), dtype=np.uint8)}))

    # Absent target masks at inference are skipped cleanly.
    out = pipeline(
        Sample(
            inputs={
                "before": np.zeros((4, 4, 3), dtype=np.uint8),
                "after": np.zeros((4, 4, 3), dtype=np.uint8),
            },
        ),
    )
    assert isinstance(out.inputs["before"], torch.Tensor)
    assert out.targets == {}


def test_albumentations_pipeline_forwards_compose_kwargs_and_wraps_errors() -> None:
    steps = [instantiate(ComponentConfig(target="HorizontalFlip", p=1.0), transform_registry)]
    # p=0.0 skips the entire Compose pipeline.
    noop = AlbumentationsPipeline(steps, inputs="image", p=0.0)
    img = np.zeros((2, 4, 3), dtype=np.uint8)
    img[:, 0, :] = 42
    out = noop(Sample(inputs={"image": img}))
    assert out.inputs["image"][:, 0, 0].tolist() == [42, 42]

    with pytest.raises(ConfigError, match="additional_targets"):
        AlbumentationsPipeline(steps, additional_targets={"aux": "image"})
    with pytest.raises(ConfigError, match=r"Invalid albumentations\.Compose"):
        AlbumentationsPipeline(steps, bogus_kw=1)
    with pytest.raises(ConfigError, match=r"Invalid albumentations\.Compose"):
        AlbumentationsPipeline(steps, p=2.0)


def test_rotate90_and_user_data_update_targets_and_non_image_inputs() -> None:
    assert transform_registry.get("Rotate90WithTarget") is Rotate90WithTarget

    with pytest.raises(ConfigError, match="task"):
        Rotate90WithTarget(task="   ")

    class _FlipCaption(albumentations.HorizontalFlip):
        _targets = (*albumentations.HorizontalFlip._targets, Targets.USER_DATA)

        def apply_to_user_data(self, data: Sample, **params: object) -> Sample:
            del params
            caption = str(data.inputs["caption"]).replace("left", "right")
            return replace(data, inputs={**data.inputs, "caption": caption})

    cfg = ComponentConfig(
        target="albumentations",
        steps=[
            {"_target_": "Rotate90WithTarget", "task": "rotation", "p": 1.0, "group_element": "r90"},
            {"_target_": "ToTensorV2"},
        ],
    )
    pipeline = instantiate(cfg, transform_registry).resolve_targets(("image",), {"image": ("seg",)})

    img = np.zeros((4, 4, 3), dtype=np.uint8)
    img[0, 1, :] = 255
    mask = np.zeros((4, 4), dtype=np.uint8)
    mask[0, 1] = 7
    out = pipeline(
        Sample(
            inputs={"image": img, "caption": "dog on left"},
            targets={"seg": mask, "rotation": 1, "species": "dog"},
        ),
    )
    expected_img = np.rot90(img, k=1).transpose(2, 0, 1)
    expected_mask = np.rot90(mask, k=1)
    assert np.array_equal(out.inputs["image"].numpy(), expected_img)
    assert np.array_equal(out.targets["seg"].numpy(), expected_mask)
    assert out.targets["species"] == "dog"
    assert out.targets["rotation"] == 2

    nested = AlbumentationsPipeline([albumentations.OneOf([_FlipCaption(p=1.0)], p=1.0)], inputs="image")
    flipped = nested(Sample(inputs={"image": img, "caption": "dog on left"}, targets={"species": "dog"}))
    assert flipped.inputs["caption"] == "dog on right"
    assert flipped.targets["species"] == "dog"


def test_albumentations_pipeline_moves_aux_masks_and_forwards_aux_user_data() -> None:
    class _ApplyAuxFactor(albumentations.HorizontalFlip):
        _targets = (*albumentations.HorizontalFlip._targets, Targets.USER_DATA)

        def apply_to_user_data(self, data: Sample, **params: object) -> Sample:
            del params
            factor = data.aux["factor"]
            return replace(data, targets={**data.targets, "scaled": factor})

    pipeline = AlbumentationsPipeline([_ApplyAuxFactor(p=1.0)], inputs="image").resolve_targets(
        ("image",),
        {"image": ("seg",)},
        {"image": ("roi_mask",)},
    )
    img = np.zeros((2, 4, 3), dtype=np.uint8)
    img[:, 0, :] = 255
    seg = np.zeros((2, 4), dtype=np.uint8)
    seg[:, 0] = 1
    roi = np.zeros((2, 4), dtype=np.uint8)
    roi[:, 0] = 3

    out = pipeline(
        Sample(
            inputs={"image": img},
            targets={"seg": seg},
            aux={"roi_mask": roi, "factor": 2.5},
        ),
    )
    assert out.inputs["image"][:, -1, 0].tolist() == [255, 255]
    assert out.targets["seg"][:, -1].tolist() == [1, 1]
    assert out.targets["scaled"] == 2.5
    assert out.aux["roi_mask"][:, -1].tolist() == [3, 3]
    assert out.aux["factor"] == 2.5


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        (1, 2),
        ("2", 3),
        (3.0, 0),
        (np.int64(1), 2),
    ],
)
def test_rotate90_with_target_parses_valid_orientations_and_wraps_mod_4(raw_value: object, expected: int) -> None:
    transform = Rotate90WithTarget(task="rotation", p=1.0)
    out = transform.apply_to_user_data(Sample(inputs={}, targets={"rotation": raw_value}), group_element="r90")
    assert out.targets["rotation"] == expected
    assert type(out.targets["rotation"]) is int


@pytest.mark.parametrize("missing_value", [None, float("nan"), np.nan, pd.NA])
def test_rotate90_with_target_preserves_missing_labels_for_ignore_index(missing_value: object) -> None:
    transform = Rotate90WithTarget(task="rotation", p=1.0)
    sample = Sample(inputs={}, targets={"rotation": missing_value})
    out = transform.apply_to_user_data(sample, group_element="r90")
    assert out is sample


def test_rotate90_with_target_rejects_missing_task_key() -> None:
    transform = Rotate90WithTarget(task="rotation", p=1.0)
    with pytest.raises(DataError, match="missing target 'rotation'"):
        transform.apply_to_user_data(Sample(inputs={}, targets={"other": 0}), group_element="r90")


def test_rotate90_with_target_supports_replay_compose_and_group_element() -> None:
    replay = albumentations.ReplayCompose([Rotate90WithTarget(task="rotation", p=1.0, group_element="r90")])
    img = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    sample = Sample(inputs={}, targets={"rotation": 1})
    first = replay(image=img, user_data=sample)
    second = albumentations.ReplayCompose.replay(first["replay"], image=img, user_data=sample)
    assert first["user_data"].targets["rotation"] == 2
    assert second["user_data"].targets["rotation"] == 2
    assert np.array_equal(first["image"], second["image"])


def test_albumentations_pipeline_accepts_scalar_targets_attribute() -> None:
    class _ImageOnly(albumentations.BasicTransform):
        _targets = Targets.IMAGE

        def apply(self, img: np.ndarray, **params: object) -> np.ndarray:
            del params
            return img

    pipeline = AlbumentationsPipeline([_ImageOnly(p=1.0)], inputs="image")
    img = np.zeros((2, 2, 3), dtype=np.uint8)
    out = pipeline(Sample(inputs={"image": img}))
    assert np.array_equal(out.inputs["image"], img)


def test_user_data_preserves_key_deletions_spatial_inputs_and_meta_isolation() -> None:
    class _MutateUserData(albumentations.HorizontalFlip):
        _targets = (*albumentations.HorizontalFlip._targets, Targets.USER_DATA)

        def apply_to_user_data(self, data: Sample, **params: object) -> Sample:
            del params
            data.meta["touched"] = True
            return Sample(
                inputs={"image": "should_not_clobber"},
                targets={k: v for k, v in data.targets.items() if k != "drop_me"},
                meta=data.meta,
                aux={},
            )

    pipeline = AlbumentationsPipeline([_MutateUserData(p=1.0)], inputs="image")
    img = np.zeros((2, 4, 3), dtype=np.uint8)
    img[:, 0, :] = 255
    original_meta = {"index": 0}
    out = pipeline(
        Sample(
            inputs={"image": img},
            targets={"keep": 1, "drop_me": 2},
            meta=original_meta,
            aux={"drop_aux": 3},
        ),
    )
    assert out.inputs["image"][:, -1, 0].tolist() == [255, 255]
    assert out.targets == {"keep": 1}
    assert out.aux == {}
    assert out.meta == {"index": 0, "touched": True}
    assert original_meta == {"index": 0}


def test_albumentations_pipeline_validates_explicit_masks() -> None:
    steps = [albumentations.HorizontalFlip(p=0.5)]
    with pytest.raises(ConfigError, match="not aligned"):
        AlbumentationsPipeline(steps, inputs="left", masks="typo_mask").resolve_targets(
            ("left", "right"),
            {"left": ("left_mask",), "right": ("right_mask",)},
        )
    with pytest.raises(ConfigError, match="not aligned"):
        AlbumentationsPipeline(steps, inputs="left", masks="right_mask").resolve_targets(
            ("left", "right"),
            {"left": ("left_mask",), "right": ("right_mask",)},
        )
    with pytest.raises(ConfigError, match="not aligned"):
        AlbumentationsPipeline(steps, inputs="left", aux_masks="right_roi").resolve_targets(
            ("left", "right"),
            aux_masks_by_image={"left": ("left_roi",), "right": ("right_roi",)},
        )
