"""Unit tests for TableDataset load -> transform -> encode flow and batch collation."""

from dataclasses import replace
from pathlib import Path

import albumentations
import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from mlfw.core import DataError, Sample
from mlfw.data.dataset import TableDataset, collate_batch
from mlfw.data.encoders import ImageEncoder, LabelEncoder, MaskEncoder, TextEncoder
from mlfw.transforms import AlbumentationsPipeline


def test_table_dataset_transforms_image_and_canonical_masks_in_lockstep(tmp_path: Path) -> None:
    img_arr = np.zeros((2, 4, 3), dtype=np.uint8)
    img_arr[:, 0, :] = 255
    mask_arr = np.zeros((2, 4), dtype=np.uint8)
    mask_arr[:, 0] = 1

    Image.fromarray(img_arr).save(tmp_path / "img.png")
    Image.fromarray(mask_arr, mode="L").save(tmp_path / "mask.png")

    frame = pd.DataFrame({"img": ["img.png"], "mask": ["mask.png"]})
    mask_encoder = MaskEncoder(name="seg", column="mask", num_classes=2, root_dir=tmp_path)
    mask_encoder.fit(frame)

    pipeline = AlbumentationsPipeline([albumentations.HorizontalFlip(p=1.0)]).bind("photo", ("seg",))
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
    label_encoder = LabelEncoder(name="label", column="label")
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
