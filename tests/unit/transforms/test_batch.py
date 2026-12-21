"""Unit tests for MixUp, CutMix, Mosaic, and BatchOneOf batch transforms."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from torch import nn

from mlfw.config import ComponentConfig, instantiate
from mlfw.core import (
    Batch,
    BatchTransform,
    BatchTransformPipeline,
    ConfigError,
    DataError,
    DatasetInfo,
    Geometry,
    InputInfo,
    Modality,
    Sample,
    TargetInfo,
)
from mlfw.losses import FocalLoss
from mlfw.transforms import BatchOneOf, CutMix, MixUp, Mosaic, transform_registry


def _classification_info(
    *,
    ignore_index: int | None = None,
    extra_inputs: dict[str, InputInfo] | None = None,
    extra_targets: dict[str, TargetInfo] | None = None,
) -> DatasetInfo:
    inputs = {"image": InputInfo("image", Modality.IMAGE), **(extra_inputs or {})}
    targets = {
        "species": TargetInfo("species", classes=("cat", "dog", "bird"), ignore_index=ignore_index),
        **(extra_targets or {}),
    }
    return DatasetInfo(inputs=inputs, targets=targets)


def test_mixup_blends_images_and_multitask_targets_with_same_weight() -> None:
    torch.manual_seed(0)
    info = _classification_info(
        extra_inputs={
            "aux_img": InputInfo("aux_img", Modality.IMAGE),
            "caption": InputInfo("caption", Modality.TEXT),
        },
        extra_targets={"score": TargetInfo("score", num_outputs=1)},
    )
    mixup: BatchTransform = MixUp(alpha=1.0).resolve_targets(info)
    assert isinstance(mixup, BatchTransformPipeline)

    img = torch.stack([torch.zeros(3, 4, 4), torch.ones(3, 4, 4), torch.full((3, 4, 4), 2.0)])
    aux_img = img * 10.0
    batch = Batch(
        inputs={"image": img.clone(), "aux_img": aux_img.clone(), "caption": ["a", "b", "c"]},
        size=3,
        targets={"species": torch.tensor([0, 1, 2]), "score": torch.tensor([0.0, 10.0, 20.0])},
        meta={"index": [0, 1, 2]},
    )

    out = mixup(batch)
    assert isinstance(out, Batch)
    assert len(out) == out.size == 3
    # Infer exact sampled lambda from sample 1 mixed with neighbor 0 (0.0 -> 1.0).
    lam = float(out.inputs["image"][1, 0, 0, 0])
    assert 0.0 < lam < 1.0
    assert torch.allclose(out.inputs["image"], torch.lerp(img.roll(1, 0), img, lam))
    assert torch.allclose(out.inputs["aux_img"], torch.lerp(aux_img.roll(1, 0), aux_img, lam))
    assert out.inputs["caption"] == ["a", "b", "c"]
    assert out.meta == {"index": [0, 1, 2]}

    expected_species = torch.tensor(
        [
            [lam, 0.0, 1.0 - lam],
            [1.0 - lam, lam, 0.0],
            [0.0, 1.0 - lam, lam],
        ],
    )
    assert torch.allclose(out.targets["species"], expected_species)
    assert torch.allclose(
        out.targets["score"], torch.lerp(batch.targets["score"].roll(1, 0), batch.targets["score"], lam)
    )
    # Original batch is never mutated in-place.
    assert torch.equal(batch.inputs["image"], img)


def test_mixup_masks_ignore_index_pairs_to_zero_without_breaking_losses() -> None:
    torch.manual_seed(1)
    info = _classification_info(ignore_index=-100)
    mixup = MixUp(alpha=1.0).resolve_targets(info)

    img = torch.randn(4, 3, 4, 4)
    # Row 1 has ignore_index; after roll(1, 0), pairs (row 1 <- row 0) and (row 2 <- row 1) touch ignore_index.
    batch = Batch(inputs={"image": img}, size=4, targets={"species": torch.tensor([0, -100, 2, 1])})
    out = mixup(batch)
    soft = out.targets["species"]

    assert soft[1].tolist() == [0.0, 0.0, 0.0]
    assert soft[2].tolist() == [0.0, 0.0, 0.0]
    assert pytest.approx(float(soft[0].sum()), abs=1e-6) == 1.0
    assert pytest.approx(float(soft[3].sum()), abs=1e-6) == 1.0

    for loss_fn in (nn.CrossEntropyLoss(ignore_index=-100), FocalLoss(ignore_index=-100)):
        logits = torch.randn(4, 3, requires_grad=True)
        loss = loss_fn(logits, soft)
        loss.backward()
        assert logits.grad is not None
        assert logits.grad[1].tolist() == [0.0, 0.0, 0.0]
        assert logits.grad[2].tolist() == [0.0, 0.0, 0.0]


def test_cutmix_patches_images_and_segmentation_masks_and_matches_surviving_area() -> None:
    torch.manual_seed(3)
    info = _classification_info(
        extra_targets={
            "seg": TargetInfo("seg", classes=("bg", "a", "b", "c"), ignore_index=255, geometry=Geometry.MASK)
        },
    )
    cutmix = CutMix(alpha=1.0).resolve_targets(info)

    img = torch.stack([torch.zeros(3, 8, 8), torch.ones(3, 8, 8)])
    mask = torch.stack([torch.full((8, 8), 255, dtype=torch.long), torch.full((8, 8), 2, dtype=torch.long)])
    batch = Batch(inputs={"image": img.clone()}, size=2, targets={"species": torch.tensor([0, 1]), "seg": mask.clone()})

    out = cutmix(batch)
    pasted = out.inputs["image"][0, 0] == 1.0
    assert pasted.any()
    assert not pasted.all()

    # Exact same spatial pixels were pasted in the segmentation mask (preserving ignore_index=255 elsewhere).
    assert torch.equal(out.targets["seg"][0] == 2, pasted)
    assert torch.equal(out.targets["seg"][0] == 255, ~pasted)
    assert torch.equal(out.targets["seg"][1] == 255, pasted)

    surviving = 1.0 - float(pasted.sum()) / 64.0
    expected = torch.tensor([[surviving, 1.0 - surviving, 0.0], [1.0 - surviving, surviving, 0.0]])
    assert torch.allclose(out.targets["species"], expected)
    assert torch.equal(batch.targets["seg"], mask)


def test_batch_mix_skips_singleton_batches_and_zero_probability() -> None:
    info = _classification_info()
    mixup = MixUp(alpha=1.0, p=1.0).resolve_targets(info)
    single = Batch(inputs={"image": torch.zeros(1, 3, 4, 4)}, size=1, targets={"species": torch.tensor([0])})
    assert mixup(single) is single

    disabled = CutMix(alpha=1.0, p=0.0).resolve_targets(info)
    pair = Batch(inputs={"image": torch.zeros(2, 3, 4, 4)}, size=2, targets={"species": torch.tensor([0, 1])})
    assert disabled(pair) is pair


def test_batch_one_of_identifies_a_child_returning_a_sample() -> None:
    def decode(x: Sample) -> Sample:
        return Sample(inputs=x.inputs)

    children: list[Any] = [decode]
    transform = BatchOneOf(children)
    with pytest.raises(DataError, match=r"BatchOneOf.*decode.*Batch.*Sample"):
        transform(Batch(inputs={}, size=1))


def test_batch_one_of_rejects_non_callable_children() -> None:
    children: list[Any] = [None]
    with pytest.raises(ConfigError, match=r"BatchOneOf.*callable.*NoneType"):
        BatchOneOf(children)


def test_batch_one_of_instantiates_from_registry_and_respects_weights_and_probability() -> None:
    cfg = ComponentConfig(
        target="BatchOneOf",
        p=1.0,
        weights=[1e-9, 1.0],
        transforms=[
            {"_target_": "MixUp", "alpha": 0.4},
            {"_target_": "CutMix", "alpha": 1.0},
        ],
    )
    combo = instantiate(cfg, transform_registry)
    assert isinstance(combo, BatchOneOf)

    # Fails if MixUp child is resolved against segmentation mask.
    seg_info = _classification_info(
        extra_targets={"seg": TargetInfo("seg", classes=("bg", "fg"), geometry=Geometry.MASK)}
    )
    with pytest.raises(ConfigError, match="CutMix"):
        combo.resolve_targets(seg_info)

    info = _classification_info()
    resolved = combo.resolve_targets(info)
    torch.manual_seed(4)
    img = torch.stack([torch.zeros(3, 8, 8), torch.ones(3, 8, 8)])
    batch = Batch(inputs={"image": img}, size=2, targets={"species": torch.tensor([0, 1])})
    out = resolved(batch)
    # Heavily weighted toward CutMix -> pixels are strictly binary {0.0, 1.0}, not blended.
    unique_vals = set(out.inputs["image"].unique().tolist())
    assert unique_vals <= {0.0, 1.0}

    noop = BatchOneOf([MixUp()], p=0.0).resolve_targets(info)
    assert noop(batch) is batch


@pytest.mark.parametrize(
    ("factory", "exc", "match"),
    [
        (lambda: MixUp(alpha=0.0), ConfigError, "alpha"),
        (lambda: MixUp(alpha=True), ConfigError, "alpha"),
        (lambda: CutMix(p=1.5), ConfigError, "'p'"),
        (lambda: MixUp(inputs="  "), ConfigError, "empty"),
        (lambda: MixUp(inputs=["a", "a"]), ConfigError, "duplicate"),
        (lambda: BatchOneOf([]), ConfigError, "at least one"),
        (lambda: BatchOneOf([MixUp()], weights=[1.0, 2.0]), ConfigError, "length"),
        (lambda: BatchOneOf([MixUp()], weights=[0.0]), ConfigError, "positive"),
        (lambda: Mosaic(split_range=(0.0, 0.5)), ConfigError, "split_range"),
        (lambda: Mosaic(split_range=(0.7, 0.3)), ConfigError, "split_range"),
        (lambda: Mosaic(split_range=(0.5, 1.0)), ConfigError, "split_range"),
        (lambda: Mosaic(split_range=(True, 0.5)), ConfigError, "split_range"),
        (lambda: Mosaic(split_range=(0.5,)), ConfigError, "split_range"),
    ],
)
def test_batch_transforms_reject_invalid_constructor_arguments(
    factory: object,
    exc: type[Exception],
    match: str,
) -> None:
    assert callable(factory)
    with pytest.raises(exc, match=match):
        factory()


def test_batch_transforms_refuse_incompatible_targets_unresolved_calls_and_shape_mismatches() -> None:
    info = _classification_info()
    batch = Batch(inputs={"image": torch.zeros(2, 3, 4, 4)}, size=2, targets={"species": torch.tensor([0, 1])})

    with pytest.raises(ConfigError, match="resolve_targets"):
        MixUp()(batch)

    open_set_info = DatasetInfo(
        inputs={"image": InputInfo("image", Modality.IMAGE)},
        targets={"person": TargetInfo("person", classes=("p0", "p1", "p2", "p3", "p4"), open_set=True)},
    )
    with pytest.raises(ConfigError, match="open-set"):
        MixUp().resolve_targets(open_set_info)
    with pytest.raises(ConfigError, match="open-set"):
        CutMix().resolve_targets(open_set_info)

    with pytest.raises(ConfigError, match="unknown or non-image"):
        MixUp(inputs="missing").resolve_targets(info)

    no_image_info = DatasetInfo(
        inputs={"text": InputInfo("text", Modality.TEXT)},
        targets={"species": TargetInfo("species", classes=("a", "b"))},
    )
    with pytest.raises(ConfigError, match="at least one image input"):
        MixUp().resolve_targets(no_image_info)

    seg_info = _classification_info(
        extra_targets={"seg": TargetInfo("seg", classes=("bg", "fg"), geometry=Geometry.MASK)}
    )
    cutmix = CutMix().resolve_targets(seg_info)
    bad_mask_batch = Batch(
        inputs={"image": torch.zeros(2, 3, 8, 8)},
        size=2,
        targets={"species": torch.tensor([0, 1]), "seg": torch.zeros(2, 4, 4, dtype=torch.long)},
    )
    with pytest.raises(DataError, match="spatial shape"):
        cutmix(bad_mask_batch)

    two_img_seg = DatasetInfo(
        inputs={"left": InputInfo("left", Modality.IMAGE), "right": InputInfo("right", Modality.IMAGE)},
        targets={"seg": TargetInfo("seg", classes=("bg", "fg"), geometry=Geometry.MASK)},
    )
    with pytest.raises(ConfigError, match="image input subset"):
        CutMix(inputs="left").resolve_targets(two_img_seg)

    mixup = MixUp().resolve_targets(info)
    uint8_batch = Batch(
        inputs={"image": torch.zeros(2, 3, 4, 4, dtype=torch.uint8)}, size=2, targets={"species": torch.tensor([0, 1])}
    )
    with pytest.raises(DataError, match="floating-point"):
        mixup(uint8_batch)

    with pytest.raises(ConfigError, match="open-set"):
        Mosaic().resolve_targets(open_set_info)
    with pytest.raises(ConfigError, match="image input subset"):
        Mosaic(inputs="left").resolve_targets(two_img_seg)

    mosaic = Mosaic().resolve_targets(seg_info)
    with pytest.raises(DataError, match="spatial shape"):
        mosaic(bad_mask_batch)
    tiny_batch = Batch(
        inputs={"image": torch.zeros(2, 3, 1, 8)},
        size=2,
        targets={"species": torch.tensor([0, 1]), "seg": torch.zeros(2, 1, 8, dtype=torch.long)},
    )
    with pytest.raises(DataError, match="spatial size >= \\(2, 2\\)"):
        mosaic(tiny_batch)


def test_mosaic_stitches_quadrants_masks_and_global_targets_by_area() -> None:
    info = DatasetInfo(
        inputs={"image": InputInfo("image", Modality.IMAGE)},
        targets={
            "species": TargetInfo("species", classes=("c0", "c1", "c2", "c3")),
            "score": TargetInfo("score", num_outputs=1),
            "seg": TargetInfo("seg", classes=("bg", "a", "b", "c"), ignore_index=255, geometry=Geometry.MASK),
        },
    )
    # Fixed split_range=(0.4, 0.4) on 5x8 gives split_y=2, split_x=3 and four distinct quadrant areas: 6, 10, 9, 15.
    mosaic = Mosaic(split_range=(0.4, 0.4)).resolve_targets(info)

    img = torch.stack([torch.full((3, 5, 8), float(i)) for i in range(4)])
    mask = torch.stack([torch.full((5, 8), v, dtype=torch.long) for v in (255, 1, 2, 3)])
    batch = Batch(
        inputs={"image": img.clone()},
        size=4,
        targets={
            "species": torch.tensor([0, 1, 2, 3]),
            "score": torch.tensor([0.0, 10.0, 20.0, 30.0]),
            "seg": mask.clone(),
        },
    )

    out = mosaic(batch)
    # Sample 0 takes quadrants from rolled samples: TL=0, TR=3 (roll 1), BL=2 (roll 2), BR=1 (roll 3).
    out0 = out.inputs["image"][0, 0]
    assert torch.equal(out0[:2, :3], torch.full((2, 3), 0.0))
    assert torch.equal(out0[:2, 3:], torch.full((2, 5), 3.0))
    assert torch.equal(out0[2:, :3], torch.full((3, 3), 2.0))
    assert torch.equal(out0[2:, 3:], torch.full((3, 5), 1.0))

    seg0 = out.targets["seg"][0]
    assert torch.equal(seg0[:2, :3], torch.full((2, 3), 255))
    assert torch.equal(seg0[:2, 3:], torch.full((2, 5), 3))
    assert torch.equal(seg0[2:, :3], torch.full((3, 3), 2))
    assert torch.equal(seg0[2:, 3:], torch.full((3, 5), 1))

    # Quadrant area shares: TL(c0)=6/40, BR(c1)=15/40, BL(c2)=9/40, TR(c3)=10/40.
    assert torch.allclose(out.targets["species"][0], torch.tensor([6.0, 15.0, 9.0, 10.0]) / 40.0)
    expected_score0 = (0.0 * 6 + 30.0 * 10 + 20.0 * 9 + 10.0 * 15) / 40.0
    assert pytest.approx(float(out.targets["score"][0]), abs=1e-5) == expected_score0
    assert torch.equal(batch.inputs["image"], img)
    assert torch.equal(batch.targets["seg"], mask)


def test_cutmix_empty_box_preserves_valid_sample_beside_ignore_index() -> None:
    info = _classification_info(ignore_index=-100)
    cutmix = CutMix(alpha=1.0).resolve_targets(info)
    # On 1x1 images CutMix always samples an empty box (shares=(1.0, 0.0)); sample 0 keeps its target.
    batch = Batch(
        inputs={"image": torch.stack([torch.zeros(3, 1, 1), torch.ones(3, 1, 1)])},
        size=2,
        targets={"species": torch.tensor([0, -100])},
    )
    out = cutmix(batch)
    assert out.targets["species"][0].tolist() == [1.0, 0.0, 0.0]
    assert out.targets["species"][1].tolist() == [0.0, 0.0, 0.0]


def test_mosaic_handles_ignore_index_short_batch_and_registry() -> None:
    info = _classification_info(ignore_index=-100)
    mosaic = instantiate(
        ComponentConfig(target="Mosaic", split_range=[0.4, 0.6], p=1.0),
        transform_registry,
    ).resolve_targets(info)
    assert isinstance(mosaic, Mosaic)

    # Row 1 has ignore_index: roll 0/1/2/3 touches row 1 in output rows 1, 2, 3, 4; row 0 stays valid.
    torch.manual_seed(0)
    batch = Batch(
        inputs={"image": torch.randn(5, 3, 8, 8)},
        size=5,
        targets={"species": torch.tensor([0, -100, 1, 2, 0])},
    )
    soft = mosaic(batch).targets["species"]
    assert pytest.approx(float(soft[0].sum()), abs=1e-6) == 1.0
    for idx in (1, 2, 3, 4):
        assert soft[idx].tolist() == [0.0, 0.0, 0.0]

    # Batch size 2 wraps around cleanly; batch size 1 and p=0.0 skip.
    pair = Batch(inputs={"image": torch.randn(2, 3, 6, 6)}, size=2, targets={"species": torch.tensor([0, 1])})
    pair_out = mosaic(pair)
    assert torch.allclose(pair_out.targets["species"].sum(dim=1), torch.ones(2))

    single = Batch(inputs={"image": torch.zeros(1, 3, 6, 6)}, size=1, targets={"species": torch.tensor([0])})
    assert mosaic(single) is single
    assert Mosaic(p=0.0).resolve_targets(info)(pair) is pair

    combo = BatchOneOf([CutMix(), Mosaic()]).resolve_targets(
        _classification_info(extra_targets={"seg": TargetInfo("seg", classes=("bg", "fg"), geometry=Geometry.MASK)}),
    )
    seg_pair = Batch(
        inputs={"image": torch.randn(2, 3, 8, 8)},
        size=2,
        targets={"species": torch.tensor([0, 1]), "seg": torch.zeros(2, 8, 8, dtype=torch.long)},
    )
    assert combo(seg_pair).targets["seg"].shape == (2, 8, 8)


def test_batch_one_of_rejects_sample_only_children_with_index() -> None:
    import albumentations

    with pytest.raises(ConfigError, match=r"BatchOneOf\.transforms\[1\].*sample transform HorizontalFlip"):
        BatchOneOf([MixUp(), albumentations.HorizontalFlip()])
