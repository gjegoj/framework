"""Unit tests for TableDataModule lifecycle, leakage prevention, open_set, and loader options."""

from collections.abc import Callable
from pathlib import Path

import albumentations
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from mlfw.core import CATALOG, Batch, ConfigError, DataError, Geometry, Modality, Stage
from mlfw.data import (
    ImageEncoder,
    LabelEncoder,
    LoaderOptions,
    MaskEncoder,
    RandomSplit,
    TableDataModule,
    TableSource,
    WeightedClassSampler,
    sampler_registry,
)
from mlfw.pipeline.bootstrap import load_builtin_packages
from mlfw.transforms import AlbumentationsPipeline


@pytest.fixture
def make_image_dataset(tmp_path: Path) -> Callable[[list[str]], tuple[Path, Path]]:
    def _factory(labels: list[str]) -> tuple[Path, Path]:
        rows = []
        for idx, label in enumerate(labels):
            img_name = f"img_{idx}.png"
            Image.new("RGB", (6, 6), color=(idx % 255, 10, 20)).save(tmp_path / img_name)
            mask_name = f"mask_{idx}.png"
            mask_arr = np.zeros((6, 6), dtype=np.uint8)
            mask_arr[0, 0] = 1
            Image.fromarray(mask_arr, mode="L").save(tmp_path / mask_name)
            rows.append({"img": img_name, "mask": mask_name, "label": label, "id": f"id_{idx}"})
        csv_path = tmp_path / "dataset.csv"
        pd.DataFrame(rows).to_csv(csv_path, index=False)
        return csv_path, tmp_path

    return _factory


def test_bootstrap_registers_data_categories_in_catalog() -> None:
    load_builtin_packages()
    categories = set(CATALOG.categories())
    assert {"sources", "splits", "inputs", "samplers"}.issubset(categories)
    assert sampler_registry.get("weighted") is WeightedClassSampler


def test_datamodule_prepare_discovers_metadata_and_serves_batches(
    make_image_dataset: Callable[[list[str]], tuple[Path, Path]],
) -> None:
    csv_path, root = make_image_dataset(["cat", "cat", "dog", "dog", "cat", "dog"])
    val_transform = AlbumentationsPipeline(
        [albumentations.Resize(4, 4), albumentations.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))],
    )

    dm = TableDataModule(
        TableSource(csv_path),
        inputs={"image": ImageEncoder("img", root_dir=root)},
        targets={
            "species": LabelEncoder("species", "label"),
            "seg": MaskEncoder("seg", "mask", num_classes=2, root_dir=root),
        },
        split=RandomSplit(val_size=0.2, test_size=0.2, seed=42),
        transforms={"image": {Stage.TRAIN: val_transform, Stage.VAL: val_transform}},
        loader=LoaderOptions(batch_size=2),
        meta_columns=("id",),
    )

    info = dm.prepare()
    assert info.inputs["image"].modality is Modality.IMAGE
    assert info.targets["species"].class_names == ("cat", "dog")
    assert info.targets["species"].num_classes == 2
    assert info.targets["seg"].geometry is Geometry.MASK
    assert info.preprocess["image"].image_size == (4, 4)
    assert info.split_sizes == {Stage.TRAIN: 3, Stage.VAL: 1, Stage.TEST: 2}

    train_batch = next(iter(dm.train_dataloader()))
    assert isinstance(train_batch, Batch)
    assert "image" in train_batch.inputs
    assert "species" in train_batch.targets
    assert "seg" in train_batch.targets

    test_batch = next(iter(dm.test_dataloader()))
    assert test_batch.inputs["image"].shape[1:3] == (4, 4)


def test_datamodule_fits_targets_strictly_on_train_and_handles_open_set(tmp_path: Path) -> None:
    for idx in range(3):
        Image.new("RGB", (4, 4)).save(tmp_path / f"{idx}.png")
    train_csv = tmp_path / "train.csv"
    val_csv = tmp_path / "val.csv"
    pd.DataFrame({"img": ["0.png", "1.png"], "label": ["cat", "dog"]}).to_csv(train_csv, index=False)
    pd.DataFrame({"img": ["2.png"], "label": ["fox"]}).to_csv(val_csv, index=False)

    closed_dm = TableDataModule(
        TableSource({Stage.TRAIN: train_csv, Stage.VAL: val_csv}),
        inputs={"image": ImageEncoder("img", root_dir=tmp_path)},
        targets={"y": LabelEncoder("y", "label")},
    )
    assert closed_dm.prepare().targets["y"].class_names == ("cat", "dog")
    with pytest.raises(DataError, match="unknown class 'fox'"):
        next(iter(closed_dm.val_dataloader()))

    open_dm = TableDataModule(
        TableSource({Stage.TRAIN: train_csv, Stage.VAL: val_csv}),
        inputs={"image": ImageEncoder("img", root_dir=tmp_path)},
        targets={"y": LabelEncoder("y", "label", open_set=True)},
    )
    open_info = open_dm.prepare()
    assert open_info.targets["y"].open_set is True
    assert open_info.targets["y"].class_names == ("cat", "dog")
    val_batch = next(iter(open_dm.val_dataloader()))
    assert val_batch.targets["y"].tolist() == [2]


def test_datamodule_applies_max_samples_per_split_without_dropping_sorted_classes(
    make_image_dataset: Callable[[list[str]], tuple[Path, Path]],
) -> None:
    csv_path, root = make_image_dataset(["a"] * 8 + ["b"] * 8)
    dm = TableDataModule(
        TableSource(csv_path),
        inputs={"image": ImageEncoder("img", root_dir=root)},
        targets={"y": LabelEncoder("y", "label")},
        split=RandomSplit(val_size=0.25, seed=0),
        max_samples=4,
    )
    info = dm.prepare()
    assert info.split_sizes == {Stage.TRAIN: 4, Stage.VAL: 4}
    assert info.targets["y"].class_names == ("a", "b")


def test_datamodule_refuses_split_and_presplit_conflicts(tmp_path: Path) -> None:
    csv_path = tmp_path / "data.csv"
    pd.DataFrame({"img": ["a.png"], "label": ["a"]}).to_csv(csv_path, index=False)

    dm_missing_split = TableDataModule(
        TableSource(csv_path),
        inputs={"image": ImageEncoder("img", root_dir=tmp_path)},
        targets={"y": LabelEncoder("y", "label")},
        split=None,
    )
    with pytest.raises(ConfigError, match="requires an explicit SplitStrategy"):
        dm_missing_split.prepare()

    dm_conflicting_split = TableDataModule(
        TableSource({Stage.TRAIN: csv_path, Stage.VAL: csv_path}),
        inputs={"image": ImageEncoder("img", root_dir=tmp_path)},
        targets={"y": LabelEncoder("y", "label")},
        split=RandomSplit(),
    )
    with pytest.raises(ConfigError, match="Conflicting configuration"):
        dm_conflicting_split.prepare()


def test_datamodule_requires_explicit_image_input_when_multiple_images_and_mask_present(tmp_path: Path) -> None:
    Image.new("RGB", (4, 4)).save(tmp_path / "a.png")
    Image.new("L", (4, 4)).save(tmp_path / "m.png")
    csv_path = tmp_path / "train.csv"
    pd.DataFrame({"left": ["a.png"], "right": ["a.png"], "mask": ["m.png"]}).to_csv(csv_path, index=False)

    dm_ambiguous = TableDataModule(
        TableSource({Stage.TRAIN: csv_path}),
        inputs={"left": ImageEncoder("left", root_dir=tmp_path), "right": ImageEncoder("right", root_dir=tmp_path)},
        targets={"seg": MaskEncoder("seg", "mask", num_classes=2, root_dir=tmp_path)},
    )
    with pytest.raises(ConfigError, match="requires explicit 'image_input'"):
        dm_ambiguous.prepare()

    dm_explicit = TableDataModule(
        TableSource({Stage.TRAIN: csv_path}),
        inputs={"left": ImageEncoder("left", root_dir=tmp_path), "right": ImageEncoder("right", root_dir=tmp_path)},
        targets={"seg": MaskEncoder("seg", "mask", num_classes=2, root_dir=tmp_path, image_input="left")},
    )
    assert dm_explicit.prepare().targets["seg"].geometry is Geometry.MASK


def test_datamodule_builds_weighted_sampler_for_imbalanced_classes(
    make_image_dataset: Callable[[list[str]], tuple[Path, Path]],
) -> None:
    csv_path, root = make_image_dataset(["major"] * 8 + ["minor"] * 2)
    dm = TableDataModule(
        TableSource({Stage.TRAIN: csv_path}),
        inputs={"image": ImageEncoder("img", root_dir=root)},
        targets={"y": LabelEncoder("y", "label")},
        loader=LoaderOptions(batch_size=4),
        sampler=WeightedClassSampler(target="y", num_samples=4),
    )
    batch = next(iter(dm.train_dataloader()))
    assert batch.targets["y"].shape == (4,)


def test_datamodule_aligns_canonical_transforms_for_custom_image_and_mask_names(tmp_path: Path) -> None:
    img_arr = np.zeros((2, 4, 3), dtype=np.uint8)
    img_arr[:, 0, :] = 255
    mask_arr = np.zeros((2, 4), dtype=np.uint8)
    mask_arr[:, 0] = 1
    Image.fromarray(img_arr).save(tmp_path / "img.png")
    Image.fromarray(mask_arr, mode="L").save(tmp_path / "mask.png")

    csv_path = tmp_path / "train.csv"
    pd.DataFrame({"photo_col": ["img.png"], "seg_col": ["mask.png"]}).to_csv(csv_path, index=False)

    flip_only = AlbumentationsPipeline([albumentations.HorizontalFlip(p=1.0)])
    dm = TableDataModule(
        TableSource({Stage.TRAIN: csv_path}),
        inputs={"photo": ImageEncoder("photo_col", root_dir=tmp_path)},
        targets={"vessel": MaskEncoder("vessel", "seg_col", root_dir=tmp_path)},
        transforms={"photo": {Stage.TRAIN: flip_only}},
        loader=LoaderOptions(batch_size=1),
    )
    batch = next(iter(dm.train_dataloader()))
    assert batch.inputs["photo"][0, :, -1, 0].tolist() == [255, 255]
    assert batch.targets["vessel"][0, :, -1].tolist() == [1, 1]


def _identity_transform(sample: dict[str, object]) -> dict[str, object]:
    return sample


def test_datamodule_accepts_plain_callable_without_preprocess_metadata(
    make_image_dataset: Callable[[list[str]], tuple[Path, Path]],
) -> None:
    csv_path, root = make_image_dataset(["a", "a", "b", "b"])
    dm = TableDataModule(
        TableSource(csv_path),
        inputs={"image": ImageEncoder("img", root_dir=root)},
        targets={"y": LabelEncoder("y", "label")},
        split=RandomSplit(val_size=0.5, seed=0),
        transforms={"image": {Stage.TRAIN: _identity_transform}},
    )

    assert dm.prepare().preprocess == {}
    assert next(iter(dm.train_dataloader())).targets["y"].shape == (2,)


def test_datamodule_rejects_unknown_transform_inputs_and_stages(tmp_path: Path) -> None:
    csv_path = tmp_path / "data.csv"
    pd.DataFrame({"img": ["a.png"], "label": ["a"]}).to_csv(csv_path, index=False)
    source = TableSource(csv_path)
    inputs = {"image": ImageEncoder("img", root_dir=tmp_path)}
    targets = {"y": LabelEncoder("y", "label")}

    with pytest.raises(ConfigError, match="transform inputs"):
        TableDataModule(
            source, inputs=inputs, targets=targets, transforms={"unknown": {Stage.TRAIN: _identity_transform}}
        )
    with pytest.raises(ConfigError, match="transform stages"):
        TableDataModule(source, inputs=inputs, targets=targets, transforms={"image": {"training": _identity_transform}})
