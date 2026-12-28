"""Unit tests for TableDataset load -> transform -> encode flow and batch collation."""

from dataclasses import replace
from pathlib import Path

import albumentations
import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from mlfw.core import ConfigError, DataError, Sample
from mlfw.data.dataset import TableDataset, collate_batch
from mlfw.data.encoders import ImageEncoder, LabelEncoder, MaskEncoder, MaskInputEncoder, RawEncoder, TextEncoder
from mlfw.transforms import AlbumentationsPipeline


def test_table_dataset_transforms_image_and_canonical_masks_in_lockstep(tmp_path: Path) -> None:
    img_arr = np.zeros((2, 4, 3), dtype=np.uint8)
    img_arr[:, 0, :] = 255
    mask_arr = np.zeros((2, 4), dtype=np.uint8)
    mask_arr[:, 0] = 1

    Image.fromarray(img_arr).save(tmp_path / "img.png")
    Image.fromarray(mask_arr, mode="L").save(tmp_path / "mask.png")

    frame = pd.DataFrame({"img": ["img.png"], "mask": ["mask.png"]})
    mask_encoder = MaskEncoder(name="seg", column="mask", classes=["bg", "fg"], root_dir=tmp_path)
    mask_encoder.fit(frame)

    pipeline = AlbumentationsPipeline([albumentations.HorizontalFlip(p=1.0)]).resolve_targets(
        ("photo",),
        {"photo": ("seg",)},
    )
    dataset = TableDataset(
        frame,
        inputs={"photo": ImageEncoder("img", root_dir=tmp_path)},
        targets={"seg": mask_encoder},
        transforms=(pipeline,),
    )

    sample = dataset[0]
    assert isinstance(sample, Sample)
    transformed_img = sample.inputs["photo"]
    transformed_mask = sample.targets["seg"]

    assert transformed_img.flags.c_contiguous
    assert transformed_img[:, -1, 0].tolist() == [255, 255]
    assert transformed_img[:, 0, 0].tolist() == [0, 0]
    assert transformed_mask[:, -1].tolist() == [1, 1]
    assert transformed_mask[:, 0].tolist() == [0, 0]


def test_collate_batch_stacks_tensors_and_preserves_text_and_meta(tmp_path: Path) -> None:
    for idx in range(2):
        Image.new("RGB", (4, 4), color=(idx * 10, 0, 0)).save(tmp_path / f"{idx}.png")

    frame = pd.DataFrame(
        {
            "img": ["0.png", "1.png"],
            "caption": ["first", "second"],
            "label": ["a", "b"],
            "sample_id": ["s0", "s1"],
        },
    )
    label_encoder = LabelEncoder(name="label", column="label", classes=["a", "b"])
    label_encoder.fit(frame)

    dataset = TableDataset(
        frame,
        inputs={"image": ImageEncoder("img", root_dir=tmp_path), "text": TextEncoder("caption")},
        targets={"label": label_encoder},
        meta_columns=("sample_id",),
    )

    batch = collate_batch([dataset[0], dataset[1]])
    assert len(batch) == 2
    assert batch.inputs["image"].shape == (2, 4, 4, 3)
    assert isinstance(batch.inputs["image"], torch.Tensor)
    assert batch.inputs["text"] == ["first", "second"]
    assert batch.targets["label"].tolist() == [0, 1]
    assert batch.meta == {"index": [0, 1], "sample_id": ["s0", "s1"]}


def test_collate_batch_rejects_empty_sequence() -> None:
    with pytest.raises(DataError, match="empty"):
        collate_batch([])


def test_table_dataset_transforms_non_image_sample_without_image_assumptions() -> None:
    frame = pd.DataFrame({"caption": ["hello world"]})
    dataset = TableDataset(
        frame,
        inputs={"caption": TextEncoder("caption")},
        targets={},
        transforms=(lambda s: replace(s, inputs={**s.inputs, "caption": str(s.inputs["caption"]).upper()}),),
    )

    sample = dataset[0]
    assert sample.inputs["caption"] == "HELLO WORLD"


def test_collate_batch_stacks_nested_tensor_mappings() -> None:
    samples = [
        Sample(
            inputs={"text": {"input_ids": torch.tensor([1, 2, 3]), "attention_mask": torch.tensor([1, 1, 0])}},
            targets={"y": torch.tensor(0)},
        ),
        Sample(
            inputs={"text": {"input_ids": torch.tensor([4, 5, 6]), "attention_mask": torch.tensor([1, 1, 1])}},
            targets={"y": torch.tensor(1)},
        ),
    ]

    batch = collate_batch(samples)
    assert batch.inputs["text"]["input_ids"].tolist() == [[1, 2, 3], [4, 5, 6]]
    assert batch.inputs["text"]["attention_mask"].tolist() == [[1, 1, 0], [1, 1, 1]]
    assert batch.targets["y"].tolist() == [0, 1]


@pytest.mark.parametrize(
    ("samples", "match"),
    [
        (
            [Sample(inputs={"a": torch.zeros(2)}), Sample(inputs={"a": torch.zeros(2), "b": torch.zeros(2)})],
            r"inputs keys \['b'\]",
        ),
        (
            [Sample(inputs={"img": torch.zeros(3, 4, 4)}), Sample(inputs={"img": torch.zeros(3, 8, 8)})],
            r"Cannot stack 'img'",
        ),
        (
            [Sample(inputs={"x": torch.zeros(2)}, targets={"y": "not_a_tensor"})],
            r"Target 'y' must encode to Tensor",
        ),
    ],
)
def test_collate_batch_rejects_mismatched_keys_shapes_and_non_tensor_targets(
    samples: list[Sample],
    match: str,
) -> None:
    with pytest.raises(DataError, match=match):
        collate_batch(samples)


def test_table_dataset_rejects_missing_meta_columns_and_preserves_transform_added_targets() -> None:
    frame = pd.DataFrame({"caption": ["hello"]})
    with pytest.raises(ConfigError, match="meta_columns"):
        TableDataset(frame, inputs={"caption": TextEncoder("caption")}, targets={}, meta_columns=("missing_col",))

    def add_rotation_target(sample: Sample) -> Sample:
        return replace(sample, targets={**sample.targets, "rotation": torch.tensor(2)})

    dataset = TableDataset(
        frame,
        inputs={"caption": TextEncoder("caption")},
        targets={},
        transforms=(add_rotation_target,),
    )
    assert dataset[0].targets["rotation"].item() == 2


def test_table_dataset_loads_aux_for_transforms_and_drops_before_batch(tmp_path: Path) -> None:
    img = np.full((4, 4, 3), 10, dtype=np.uint8)
    Image.fromarray(img).save(tmp_path / "img.png")
    roi = np.zeros((4, 4), dtype=np.uint8)
    roi[:, 0] = 1
    Image.fromarray(roi, mode="L").save(tmp_path / "roi.png")
    seg = np.full((4, 4), 2, dtype=np.uint8)
    Image.fromarray(seg, mode="L").save(tmp_path / "seg.png")

    frame = pd.DataFrame({"img": ["img.png"], "roi": ["roi.png"], "seg": ["seg.png"], "boost": [50]})

    def brighten_in_roi(sample: Sample) -> Sample:
        image = sample.inputs["image"].copy()
        image[sample.aux["roi_mask"] > 0] += int(sample.aux["boost"])
        return Sample(inputs={"image": image}, targets=sample.targets, meta=sample.meta, aux=sample.aux)

    flip = AlbumentationsPipeline([albumentations.HorizontalFlip(p=1.0)]).resolve_targets(
        ("image",),
        {"image": ("seg",)},
        {"image": ("roi_mask",)},
    )
    seg_enc = MaskEncoder(name="seg", column="seg", classes=["bg", "cat", "dog"], root_dir=tmp_path)
    seg_enc.fit(frame)

    dataset = TableDataset(
        frame,
        inputs={"image": ImageEncoder("img", root_dir=tmp_path)},
        targets={"seg": seg_enc},
        aux={
            "roi_mask": MaskInputEncoder("roi", root_dir=tmp_path),
            "boost": RawEncoder("boost"),
        },
        transforms=(flip, brighten_in_roi),
    )

    sample = dataset[0]
    # ROI was flipped to the right edge (col -1) before brighten_in_roi ran.
    assert sample.inputs["image"][:, -1, 0].tolist() == [60, 60, 60, 60]
    assert sample.inputs["image"][:, 0, 0].tolist() == [10, 10, 10, 10]
    # Target segmentation mask stayed untouched.
    assert sample.targets["seg"].unique().tolist() == [2]
    # Aux inputs are dropped after transforms and never leak into Batch.
    assert sample.aux == {}
    batch = collate_batch([sample])
    assert set(batch.inputs) == {"image"}
    assert set(batch.targets) == {"seg"}


def test_table_dataset_auto_includes_source_column_in_meta() -> None:
    from mlfw.data.sources import SOURCE_COLUMN

    frame = pd.DataFrame({"caption": ["a", "b", "c"], SOURCE_COLUMN: ["web", "clinic", "web"]})
    dataset = TableDataset(frame, inputs={"caption": TextEncoder("caption")}, targets={})
    assert dataset.source_names == ("web", "clinic")
    batch = collate_batch([dataset[i] for i in range(len(dataset))])
    assert batch.meta[SOURCE_COLUMN] == ["web", "clinic", "web"]
