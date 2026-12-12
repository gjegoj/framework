"""Unit tests for pure tabular data preparation (splits, leakage prevention, open_set, samplers)."""

from collections.abc import Callable
from pathlib import Path

import albumentations
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from mlfw.core import CATALOG, ConfigError, DataError, Geometry, Modality, Sample, Stage, TargetInfo
from mlfw.data import (
    IdentityEncoder,
    ImageEncoder,
    LabelEncoder,
    MaskEncoder,
    RandomSplit,
    StratifiedSplit,
    TableSource,
    WeightedClassSampler,
    prepare_table_data,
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


@pytest.mark.parametrize("info", [TargetInfo("wrong"), TargetInfo("species", has_target=False)])
def test_fitted_encoder_must_describe_the_declared_target(
    make_image_dataset: Callable[[list[str]], tuple[Path, Path]], info: TargetInfo
) -> None:
    class BrokenEncoder(LabelEncoder):
        def fit(self, train_frame: pd.DataFrame) -> TargetInfo:
            return info

    path, root = make_image_dataset(["cat", "dog"] * 5)
    with pytest.raises(ConfigError, match=r"species.*TargetInfo"):
        prepare_table_data(
            TableSource(path),
            inputs={"image": ImageEncoder("img", root_dir=root)},
            targets={"species": BrokenEncoder("species", "label", classes=["cat", "dog"])},
            split=RandomSplit(val_size=0.2, seed=42),
        )


def test_prepare_table_data_discovers_metadata_and_builds_split_datasets(
    make_image_dataset: Callable[[list[str]], tuple[Path, Path]],
) -> None:
    csv_path, root = make_image_dataset(["cat", "dog"] * 5)
    val_transform = AlbumentationsPipeline(
        [albumentations.Resize(4, 4), albumentations.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))],
    )

    prepared = prepare_table_data(
        TableSource(csv_path),
        inputs={"image": ImageEncoder("img", root_dir=root)},
        targets={
            "species": LabelEncoder("species", "label", classes=["cat", "dog"]),
            "seg": MaskEncoder("seg", "mask", classes=["bg", "fg"], root_dir=root),
        },
        split=StratifiedSplit("label", val_size=0.2, test_size=0.2, seed=42),
        transforms={Stage.TRAIN: (val_transform,), Stage.VAL: (val_transform,), Stage.TEST: (val_transform,)},
        meta_columns=("id",),
    )

    assert prepared.info.inputs["image"].modality is Modality.IMAGE
    assert prepared.info.targets["species"].classes == ("cat", "dog")
    assert prepared.info.targets["species"].num_classes == 2
    assert prepared.info.targets["seg"].geometry is Geometry.MASK
    assert prepared.info.split_sizes == {Stage.TRAIN: 6, Stage.VAL: 2, Stage.TEST: 2}
    assert set(prepared.datasets) == {Stage.TRAIN, Stage.VAL, Stage.TEST}

    sample = prepared.datasets[Stage.TEST][0]
    assert sample.inputs["image"].shape == (4, 4, 3)
    assert "id" in sample.meta
    assert sample.meta["_source"] == csv_path.stem


def test_prepare_table_data_validates_closed_set_upfront_and_supports_identity_open_set(tmp_path: Path) -> None:
    for idx in range(3):
        Image.new("RGB", (4, 4)).save(tmp_path / f"{idx}.png")
    train_csv = tmp_path / "train.csv"
    val_csv = tmp_path / "val.csv"
    pd.DataFrame({"img": ["0.png", "1.png"], "label": ["cat", "dog"]}).to_csv(train_csv, index=False)
    pd.DataFrame({"img": ["2.png"], "label": ["fox"]}).to_csv(val_csv, index=False)

    with pytest.raises(DataError, match=r"unknown class.*'fox'"):
        prepare_table_data(
            TableSource({Stage.TRAIN: train_csv, Stage.VAL: val_csv}),
            inputs={"image": ImageEncoder("img", root_dir=tmp_path)},
            targets={"y": LabelEncoder("y", "label", classes=["cat", "dog"])},
        )

    opened = prepare_table_data(
        TableSource({Stage.TRAIN: train_csv, Stage.VAL: val_csv}),
        inputs={"image": ImageEncoder("img", root_dir=tmp_path)},
        targets={"y": IdentityEncoder("y", "label")},
    )
    assert opened.info.targets["y"].open_set is True
    assert opened.info.targets["y"].classes == ("cat", "dog")
    assert int(opened.datasets[Stage.VAL][0].targets["y"].item()) == 2


def test_prepare_table_data_applies_max_samples_count_and_fraction(
    make_image_dataset: Callable[[list[str]], tuple[Path, Path]],
) -> None:
    csv_path, root = make_image_dataset(["a"] * 8 + ["b"] * 8)

    by_count = prepare_table_data(
        TableSource(csv_path),
        inputs={"image": ImageEncoder("img", root_dir=root)},
        targets={"y": LabelEncoder("y", "label", classes=["a", "b"])},
        split=RandomSplit(val_size=0.25, seed=0),
        max_samples=4,
    )
    assert by_count.info.split_sizes == {Stage.TRAIN: 4, Stage.VAL: 4}
    assert by_count.info.targets["y"].classes == ("a", "b")

    by_frac = prepare_table_data(
        TableSource(csv_path),
        inputs={"image": ImageEncoder("img", root_dir=root)},
        targets={"y": LabelEncoder("y", "label", classes=["a", "b"])},
        split=RandomSplit(val_size=0.25, seed=0),
        max_samples=0.5,
    )
    assert by_frac.info.split_sizes == {Stage.TRAIN: 6, Stage.VAL: 2}


def test_prepare_table_data_refuses_split_and_presplit_conflicts(tmp_path: Path) -> None:
    csv_path = tmp_path / "data.csv"
    pd.DataFrame({"img": ["a.png"], "label": ["a"]}).to_csv(csv_path, index=False)

    with pytest.raises(ConfigError, match="requires an explicit SplitStrategy"):
        prepare_table_data(
            TableSource(csv_path),
            inputs={"image": ImageEncoder("img", root_dir=tmp_path)},
            targets={"y": LabelEncoder("y", "label", classes=["a", "b"])},
            split=None,
        )

    with pytest.raises(ConfigError, match="Conflicting configuration"):
        prepare_table_data(
            TableSource({Stage.TRAIN: csv_path, Stage.VAL: csv_path}),
            inputs={"image": ImageEncoder("img", root_dir=tmp_path)},
            targets={"y": LabelEncoder("y", "label", classes=["a", "b"])},
            split=RandomSplit(),
        )


def test_prepare_table_data_builds_weighted_sampler(
    make_image_dataset: Callable[[list[str]], tuple[Path, Path]],
) -> None:
    csv_path, root = make_image_dataset(["major"] * 8 + ["minor"] * 2)
    prepared = prepare_table_data(
        TableSource({Stage.TRAIN: csv_path}),
        inputs={"image": ImageEncoder("img", root_dir=root)},
        targets={"y": LabelEncoder("y", "label", classes=["major", "minor"])},
        sampler=WeightedClassSampler(column="label", num_samples=4),
    )
    assert prepared.train_sampler is not None
    assert len(list(prepared.train_sampler)) == 4


def _identity_transform(sample: Sample) -> Sample:
    return sample


def test_prepare_table_data_applies_only_explicit_stage_transforms(
    make_image_dataset: Callable[[list[str]], tuple[Path, Path]],
) -> None:
    csv_path, root = make_image_dataset(["a", "a", "b", "b", "a", "b"])
    resize = AlbumentationsPipeline([albumentations.Resize(2, 2)])
    prepared = prepare_table_data(
        TableSource(csv_path),
        inputs={"image": ImageEncoder("img", root_dir=root)},
        targets={"y": LabelEncoder("y", "label", classes=["a", "b"])},
        split=RandomSplit(val_size=0.2, test_size=0.2, seed=0),
        transforms={Stage.TRAIN: (_identity_transform,), Stage.VAL: (resize,)},
    )

    assert prepared.datasets[Stage.VAL][0].inputs["image"].shape[:2] == (2, 2)
    assert prepared.datasets[Stage.TEST][0].inputs["image"].shape[:2] == (6, 6)


def test_prepare_table_data_rejects_unknown_transform_stages(tmp_path: Path) -> None:
    csv_path = tmp_path / "data.csv"
    pd.DataFrame({"img": ["a.png"], "label": ["a"]}).to_csv(csv_path, index=False)

    with pytest.raises(ConfigError, match="transform stages"):
        prepare_table_data(
            TableSource(csv_path),
            inputs={"image": ImageEncoder("img", root_dir=tmp_path)},
            targets={"y": LabelEncoder("y", "label", classes=["a", "b"])},
            transforms={"training": (_identity_transform,)},
        )
