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
from mlfw.transforms import AlbumentationsPipeline, Rotate90WithTarget, extract_normalization, transform_registry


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
    pipeline: SampleTransform = raw_pipeline.resolve_targets(("photo",), {"photo": ("seg", "vessel")})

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
    assert isinstance(out, Sample)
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
        (" 0 ", 1),
        (3.0, 0),
        (np.int64(1), 2),
        (np.float32(2), 3),
    ],
)
def test_rotate90_with_target_parses_valid_orientations_and_wraps_mod_4(raw_value: object, expected: int) -> None:
    transform = Rotate90WithTarget(task="rotation", p=1.0)
    out = transform.apply_to_user_data(Sample(inputs={}, targets={"rotation": raw_value}), group_element="r90")
    assert out.targets["rotation"] == expected
    assert type(out.targets["rotation"]) is int


@pytest.mark.parametrize("raw", [90, "90", -1, 1.5, True, "left"])
def test_rotate90_rejects_invalid_quarter_turns_even_on_identity(raw: object) -> None:
    transform = Rotate90WithTarget(task="rotation", group_element="e")
    with pytest.raises(DataError, match=r"rotation.*quarter.turn.*0\.\.3") as error:
        transform.apply_to_user_data(Sample(inputs={}, targets={"rotation": raw}), group_element="e")
    assert repr(raw) in str(error.value)


@pytest.mark.parametrize("missing_value", [None, float("nan"), np.nan, np.float32("nan"), pd.NA])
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


def test_pipeline_rejects_partial_masks_for_the_selected_image() -> None:
    pipeline = AlbumentationsPipeline([albumentations.HorizontalFlip(p=1.0)], inputs="left", masks=["region"])
    with pytest.raises(ConfigError, match=r"masks.*parts.*left"):
        pipeline.resolve_targets(("left", "right"), {"left": ("region", "parts")})


def test_pipeline_rejects_partial_aux_masks_for_the_selected_image() -> None:
    pipeline = AlbumentationsPipeline([albumentations.HorizontalFlip(p=1.0)], inputs="left", aux_masks=["roi"])
    with pytest.raises(ConfigError, match=r"aux_masks.*edges.*left"):
        pipeline.resolve_targets(("left", "right"), aux_masks_by_image={"left": ("roi", "edges")})


def test_pipeline_resolves_all_masks_for_selected_inputs_in_declared_order() -> None:
    pipeline = AlbumentationsPipeline(
        [albumentations.HorizontalFlip(p=1.0)], inputs="left", masks=["parts", "region"], aux_masks=[]
    ).resolve_targets(
        ("left", "right"),
        {"left": ("region", "parts"), "right": ("other",)},
        {"left": ("roi", "edges"), "right": ("other_roi",)},
    )
    assert pipeline.masks == ("parts", "region")
    assert pipeline.aux_masks == ("roi", "edges")


def test_repeated_views_log_shared_input_once_at_resolution(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level("INFO", logger=AlbumentationsPipeline.__module__)
    sample = Sample(inputs={"photo": np.zeros((4, 4, 3), dtype=np.float32)})
    AlbumentationsPipeline([albumentations.ToTensorV2()]).resolve_targets(("photo",))(sample)
    assert not caplog.messages

    pipeline = AlbumentationsPipeline([albumentations.ToTensorV2()], views=2).resolve_targets(("photo",))
    assert len(caplog.messages) == 1
    assert "photo" in caplog.messages[0] and "in-place" in caplog.messages[0]
    caplog.clear()
    pipeline(sample)
    pipeline(sample)
    assert not caplog.messages


def _make_counter_add() -> albumentations.ImageOnlyTransform:
    from albumentations.core.transforms_interface import SampledParams

    class _CounterAdd(albumentations.ImageOnlyTransform):
        def __init__(self, p: float = 1.0) -> None:
            super().__init__(p=p)
            self.count = 0

        def sample_parameters(
            self,
            params: dict[str, object],
            data: dict[str, object],
            targets: object,
            sampling: object,
        ) -> SampledParams:
            del params, data, targets, sampling
            self.count += 1
            return SampledParams(params={"delta": self.count})

        def apply(self, img: np.ndarray, delta: int = 0, **params: object) -> np.ndarray:
            del params
            return np.asarray(img + delta)

    return _CounterAdd()


def test_albumentations_pipeline_views_stacks_repeated_draws() -> None:
    to_tensor = instantiate(ComponentConfig(target="ToTensorV2"), transform_registry)
    views_pipe = AlbumentationsPipeline(
        [_make_counter_add(), albumentations.ToFloat(max_value=1.0), to_tensor],
        views=3,
    ).resolve_targets(("photo",))
    assert views_pipe.views == 3
    assert views_pipe.independent is False

    out = views_pipe(Sample(inputs={"photo": np.zeros((4, 4, 3), dtype=np.uint8)}, targets={}, meta={"index": 7}))
    stacked = out.inputs["photo"]
    assert isinstance(stacked, torch.Tensor)
    expected = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)[:, None, None, None].expand(3, 3, 4, 4)
    torch.testing.assert_close(stacked, expected, rtol=0.0, atol=0.0)
    assert out.meta == {"index": 7}


def test_albumentations_pipeline_independent_vs_shared_draws_and_fixed_seed() -> None:
    zero_img = np.zeros((4, 4, 3), dtype=np.float32)
    sample = Sample(
        inputs={"anchor": zero_img.copy(), "positive": zero_img.copy(), "negative": zero_img.copy()},
        targets={"pref": 1},
        meta={"index": 3},
    )

    joint_out = AlbumentationsPipeline([_make_counter_add()]).resolve_targets(("anchor", "positive", "negative"))(
        sample,
    )
    for key in ("anchor", "positive", "negative"):
        np.testing.assert_array_equal(joint_out.inputs[key], np.full((4, 4, 3), 1.0, dtype=np.float32))

    indep_pipe = AlbumentationsPipeline([_make_counter_add()], independent=True).resolve_targets(
        ("anchor", "positive", "negative"),
    )
    assert indep_pipe.independent is True
    assert indep_pipe.views == 1
    indep_out = indep_pipe(sample)
    for key, value in (("anchor", 1.0), ("positive", 2.0), ("negative", 3.0)):
        np.testing.assert_array_equal(indep_out.inputs[key], np.full((4, 4, 3), value, dtype=np.float32))
    assert indep_out.targets == {"pref": 1}
    assert indep_out.meta == {"index": 3}

    subset_out = AlbumentationsPipeline(
        [_make_counter_add()],
        inputs=("positive", "negative"),
        independent=True,
    ).resolve_targets(("anchor", "positive", "negative"))(sample)
    for key, value in (("anchor", 0.0), ("positive", 1.0), ("negative", 2.0)):
        np.testing.assert_array_equal(subset_out.inputs[key], np.full((4, 4, 3), value, dtype=np.float32))

    steps_cfg = [
        {"_target_": "RandomResizedCrop", "size": [16, 16], "scale": [0.2, 1.0]},
        {"_target_": "HorizontalFlip", "p": 0.5},
        {"_target_": "Normalize"},
        {"_target_": "ToTensorV2"},
    ]
    ref = instantiate(ComponentConfig(target="albumentations", seed=42, steps=steps_cfg), transform_registry)
    indep_seeded = instantiate(
        ComponentConfig(target="albumentations", seed=42, independent=True, steps=steps_cfg),
        transform_registry,
    ).resolve_targets(("first", "second"))
    raw = np.arange(32 * 32 * 3, dtype=np.uint8).reshape(32, 32, 3)
    expected_first = ref(Sample(inputs={"image": raw})).inputs["image"]
    expected_second = ref(Sample(inputs={"image": raw})).inputs["image"]
    actual = indep_seeded(Sample(inputs={"first": raw, "second": raw}))
    torch.testing.assert_close(actual.inputs["first"], expected_first, rtol=0.0, atol=0.0)
    torch.testing.assert_close(actual.inputs["second"], expected_second, rtol=0.0, atol=0.0)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"views": True}, "views"),
        ({"views": 0}, "views"),
        ({"independent": 1}, "independent"),
        ({"views": 2, "independent": True}, "cannot be combined"),
        ({"inputs": ("a", "b"), "views": 2}, "exactly one"),
    ],
)
def test_albumentations_pipeline_rejects_invalid_views_and_independent_options(
    kwargs: dict[str, object],
    match: str,
) -> None:
    to_tensor = instantiate(ComponentConfig(target="ToTensorV2"), transform_registry)
    with pytest.raises(ConfigError, match=match):
        AlbumentationsPipeline([to_tensor], **kwargs)  # type: ignore[arg-type]


def test_albumentations_pipeline_rejects_masks_user_data_and_multi_input_views_on_resolve() -> None:
    to_tensor = instantiate(ComponentConfig(target="ToTensorV2"), transform_registry)
    with pytest.raises(ConfigError, match="exactly one"):
        AlbumentationsPipeline([to_tensor], views=2).resolve_targets(("a", "b"))

    nested_rot = albumentations.OneOf([Rotate90WithTarget(task="rot", p=1.0)], p=1.0)
    for kwargs in ({"views": 2}, {"independent": True}):
        with pytest.raises(ConfigError, match="masks"):
            AlbumentationsPipeline([to_tensor], **kwargs).resolve_targets(("image",), {"image": ("seg",)})
        with pytest.raises(ConfigError, match="masks"):
            AlbumentationsPipeline([to_tensor], **kwargs).resolve_targets(
                ("image",), aux_masks_by_image={"image": ("roi",)}
            )
        with pytest.raises(ConfigError, match="USER_DATA"):
            AlbumentationsPipeline([nested_rot], **kwargs)


def test_albumentations_pipeline_rejects_invalid_view_outputs() -> None:
    to_tensor = instantiate(ComponentConfig(target="ToTensorV2"), transform_registry)
    uint8_pipe = AlbumentationsPipeline([to_tensor], views=2).resolve_targets(("image",))
    with pytest.raises(DataError, match="floating-point"):
        uint8_pipe(Sample(inputs={"image": np.zeros((8, 8, 3), dtype=np.uint8)}))

    class _VaryingSize(albumentations.ImageOnlyTransform):
        def __init__(self) -> None:
            super().__init__(p=1.0)
            self.calls = 0

        def apply(self, img: np.ndarray, **params: object) -> np.ndarray:
            del params
            self.calls += 1
            size = 4 if self.calls == 1 else 6
            return img[:size, :size, :]

    class _VaryingDtype(albumentations.ImageOnlyTransform):
        def __init__(self) -> None:
            super().__init__(p=1.0)
            self.calls = 0

        def apply(self, img: np.ndarray, **params: object) -> np.ndarray:
            del params
            self.calls += 1
            return img.astype(np.float32 if self.calls == 1 else np.float64)

    with pytest.raises(DataError, match="shape"):
        AlbumentationsPipeline([_VaryingSize(), to_tensor], views=2).resolve_targets(("image",))(
            Sample(inputs={"image": np.zeros((8, 8, 3), dtype=np.float32)}),
        )
    with pytest.raises(DataError, match="float64"):
        AlbumentationsPipeline([_VaryingDtype(), to_tensor], views=2).resolve_targets(("image",))(
            Sample(inputs={"image": np.zeros((8, 8, 3), dtype=np.float32)}),
        )


def test_joint_shape_mismatch_identifies_dataset_inputs() -> None:
    pipeline = AlbumentationsPipeline([albumentations.Resize(3, 3)]).resolve_targets(("left", "right"))
    sample = Sample(inputs={"left": np.zeros((2, 2, 3), dtype=np.uint8), "right": np.zeros((4, 4, 3), dtype=np.uint8)})
    with pytest.raises(DataError, match=r"left.*right") as error:
        pipeline(sample)
    assert isinstance(error.value.__cause__, ValueError)
    assert "is_check_shapes" in str(error.value)


def test_extract_normalization_handles_nesting_probabilities_and_conflicts(
    caplog: pytest.LogCaptureFixture,
) -> None:
    norm_a = albumentations.Normalize(mean=(0.5, 0.5, 0.5), std=(0.25, 0.25, 0.25))
    norm_b = albumentations.Normalize(mean=(0.1, 0.2, 0.3), std=(0.4, 0.5, 0.6))
    expected_a = {"mean": [0.5, 0.5, 0.5], "std": [0.25, 0.25, 0.25], "max_pixel_value": 255.0}

    # Nested Sequential with p=1.0 is extracted.
    nested = AlbumentationsPipeline([albumentations.Sequential([norm_a], p=1.0)]).resolve_targets(("image",))
    assert extract_normalization([nested]) == {"image": expected_a}

    # Container p < 1.0, OneOf, OneOrOther, SelectiveChannelTransform, or min_max -> omitted.
    stochastic_compose = AlbumentationsPipeline([norm_a], p=0.5).resolve_targets(("image",))
    assert extract_normalization([stochastic_compose]) == {}

    one_of = AlbumentationsPipeline([albumentations.OneOf([norm_a], p=1.0)]).resolve_targets(("image",))
    assert extract_normalization([one_of]) == {}

    one_or_other = AlbumentationsPipeline(
        [albumentations.OneOrOther(norm_a, albumentations.NoOp(), p=1.0)]
    ).resolve_targets(("image",))
    assert extract_normalization([one_or_other]) == {}

    selective = AlbumentationsPipeline(
        [albumentations.SelectiveChannelTransform([norm_a], channels=[0], p=1.0)]
    ).resolve_targets(("image",))
    assert extract_normalization([selective]) == {}

    min_max = AlbumentationsPipeline([albumentations.Normalize(normalization="min_max")]).resolve_targets(("image",))
    assert extract_normalization([min_max]) == {}

    # Any two Normalize transforms targeting the same input (even identical) omit manifest stats with a warning.
    first = AlbumentationsPipeline([norm_a]).resolve_targets(("image",))
    same = AlbumentationsPipeline([norm_a]).resolve_targets(("image",))
    with caplog.at_level("WARNING", logger="mlfw.transforms.albumentations"):
        assert extract_normalization([first, same]) == {}
    assert "multiple normalization" in caplog.text

    different = AlbumentationsPipeline([norm_b]).resolve_targets(("image",))
    caplog.clear()
    with caplog.at_level("WARNING", logger="mlfw.transforms.albumentations"):
        assert extract_normalization([first, different]) == {}
    assert "multiple normalization" in caplog.text

    conditional = AlbumentationsPipeline([albumentations.Normalize(p=0.5)]).resolve_targets(("image",))
    caplog.clear()
    with caplog.at_level("WARNING", logger="mlfw.transforms.albumentations"):
        assert extract_normalization([first, conditional]) == {}
    assert "multiple normalization" in caplog.text
