"""Unit tests for core domain entities, taxonomy enums, ABCs, and Protocol ports."""

from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import pytest

from mlfw.core import (
    Batch,
    BatchTransform,
    BatchTransformPipeline,
    Category,
    ConfigError,
    DataError,
    DatasetInfo,
    ExperimentTracker,
    FrameworkError,
    Geometry,
    ImageAligned,
    ImageTransformPipeline,
    InputInfo,
    Layout,
    Modality,
    ModelError,
    RegistryError,
    RunResult,
    Sample,
    SampleTransform,
    SplitStrategy,
    Stage,
    TargetEncoder,
    TargetInfo,
    TensorInfo,
    normalize_value_range,
)


def test_taxonomy_enums_work_as_strings_and_closed_sets() -> None:
    assert Stage.TRAIN == "train"
    assert set(Stage) == {Stage.TRAIN, Stage.VAL, Stage.TEST}
    assert Modality.IMAGE == "image"
    assert set(Modality) == {Modality.IMAGE, Modality.TEXT, Modality.TABULAR}
    assert Geometry.MASK == "mask"
    assert set(Geometry) == {Geometry.NONE, Geometry.IMAGE, Geometry.MASK}
    assert Category.TASKS == "tasks"
    assert {
        Category.SOURCES,
        Category.SPLITS,
        Category.INPUTS,
        Category.TARGETS,
        Category.SAMPLERS,
        Category.TRANSFORMS,
        Category.MODELS,
        Category.PROJECTIONS,
        Category.HEADS,
        Category.TASKS,
        Category.LOSSES,
        Category.METRICS,
        Category.OPTIMIZERS,
        Category.SCHEDULERS,
        Category.CALLBACKS,
        Category.TRACKING,
        Category.EXPORT,
    } == set(Category)


def test_target_info_derives_num_classes_and_validates_invariants() -> None:
    info = TargetInfo(name="species", classes=("cat", "dog", "fox"))
    assert info.classes == ("cat", "dog", "fox")
    assert info.num_classes == 3
    assert info.geometry is Geometry.NONE
    assert info.open_set is False

    with pytest.raises(ConfigError, match="non-empty"):
        TargetInfo(name="species", classes=())

    with pytest.raises(ConfigError, match="duplicates"):
        TargetInfo(name="species", classes=("cat", "cat"))

    with pytest.raises(ConfigError, match="open_set=True"):
        TargetInfo(name="identity", open_set=True)


def test_target_presence_is_independent_of_class_and_shape_metadata() -> None:
    assert TargetInfo("custom").has_target is True
    assert TargetInfo("appearance", has_target=False).has_target is False
    invalid: Any = "false"
    with pytest.raises(ConfigError, match="has_target must be a boolean"):
        TargetInfo("appearance", has_target=invalid)


@pytest.mark.parametrize(
    "extra",
    [
        {"classes": ("a", "b")},
        {"num_outputs": 1},
        {"ignore_index": 0},
        {"geometry": Geometry.MASK},
        {"open_set": True},
        {"value_range": (0.0, 1.0)},
    ],
)
def test_absent_target_rejects_encoder_metadata(extra: dict[str, Any]) -> None:
    with pytest.raises(ConfigError, match=r"appearance.*has_target"):
        TargetInfo("appearance", has_target=False, **extra)


def test_target_info_validates_value_range_invariants() -> None:
    assert normalize_value_range([0, 10], context="test") == (0.0, 10.0)
    info = TargetInfo(name="age", num_outputs=1, value_range=(0.0, 100.0))
    assert info.value_range == (0.0, 100.0)

    with pytest.raises(ConfigError, match="value_range"):
        TargetInfo(name="age", classes=("a", "b"), value_range=(0.0, 1.0))


@pytest.mark.parametrize(
    "bad_range",
    [
        (0.0,),
        (0.0, 1.0, 2.0),
        (10.0, 10.0),
        (10.0, 5.0),
        (False, True),
        (0.0, float("inf")),
        (float("nan"), 1.0),
        "01",
    ],
)
def test_target_info_rejects_invalid_value_range(bad_range: Any) -> None:
    with pytest.raises(ConfigError, match="value_range"):
        TargetInfo(name="age", num_outputs=1, value_range=bad_range)


def test_dataset_task_and_run_entities_defaults() -> None:
    info = DatasetInfo(
        inputs={"image": InputInfo(name="image", modality=Modality.IMAGE)},
        targets={
            "species": TargetInfo(
                name="species",
                classes=("cat", "dog", "fox"),
            ),
        },
        split_sizes={Stage.TRAIN: 80, Stage.VAL: 20},
    )
    batch = Batch(inputs={"image": "placeholder"}, size=1)
    result = RunResult(run_dir=Path("outputs/exp"))

    assert info.targets["species"].num_classes == 3
    assert batch.targets == {}
    assert result.best_checkpoint is None
    assert result.exported == {}


def test_split_strategy_abc_accepts_concrete_subclass() -> None:
    class CustomSplit(SplitStrategy):
        def split(self, frame: object) -> dict[str, list[int]]:
            return {Stage.TRAIN: [0], Stage.VAL: [1]}

    strategy = CustomSplit()
    assert isinstance(strategy, SplitStrategy)
    assert strategy.split([]) == {"train": [0], "val": [1]}


def test_sample_transform_protocol_accepts_structural_implementation() -> None:
    class CustomTransform:
        def __call__(self, sample: Sample) -> Sample:
            return sample

    class CustomBatchTransform:
        def __call__(self, batch: Batch) -> Batch:
            return batch

    assert isinstance(CustomTransform(), SampleTransform)
    assert isinstance(CustomBatchTransform(), BatchTransform)


@pytest.mark.parametrize(
    "abstract_cls",
    [SplitStrategy, ExperimentTracker, TargetEncoder, ImageTransformPipeline, BatchTransformPipeline],
)
def test_incomplete_abc_extension_point_refuses_instantiation(abstract_cls: type[object]) -> None:
    class Incomplete(abstract_cls):  # type: ignore[valid-type, misc]
        pass

    with pytest.raises(TypeError, match="abstract method"):
        Incomplete()


def test_batch_requires_explicit_size_even_for_sized_inputs() -> None:
    kwargs: dict[str, Any] = {"inputs": {"text": ["a", "b"]}}
    with pytest.raises(TypeError, match="size"):
        Batch(**kwargs)


@pytest.mark.parametrize("size", [None, 0, -1, True, 1.5, "2"])
def test_batch_rejects_invalid_size_at_construction(size: Any) -> None:
    with pytest.raises(ConfigError, match=r"Batch.size.*positive integer"):
        Batch(inputs={}, size=size)


def test_batch_is_frozen_and_tracks_size() -> None:
    explicit = Batch(inputs={"text": ["a", "b", "c"]}, size=3)
    assert len(explicit) == explicit.size == 3

    with pytest.raises(FrozenInstanceError):
        explicit.inputs = {}  # type: ignore[misc]

    class _Movable:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def to(self, device: str) -> "_Movable":
            return _Movable(f"{self.tag}@{device}")

    moved = Batch(inputs={"x": _Movable("a"), "text": ["hi"]}, meta={"id": [1]}, size=1).to("cpu")
    assert moved.inputs["x"].tag == "a@cpu"
    assert moved.inputs["text"] == ["hi"]
    assert len(moved) == moved.size == 1


def test_target_encoder_isp_keeps_optional_protocols_separate() -> None:
    assert not hasattr(TargetEncoder, "image_input")
    assert hasattr(TargetEncoder, "validate")

    class _MaskLike:
        @property
        def image_input(self) -> str | None:
            return "photo"

    assert isinstance(_MaskLike(), ImageAligned)


def test_error_hierarchy_inherits_standard_python_exception_bases() -> None:
    assert issubclass(ConfigError, (FrameworkError, ValueError))
    assert issubclass(DataError, (FrameworkError, ValueError))
    assert issubclass(RegistryError, (FrameworkError, LookupError))
    assert issubclass(ModelError, (FrameworkError, RuntimeError))


@pytest.mark.parametrize(
    ("layout", "channels"),
    [("volume", 16), ("tokens", 16), (Layout.SPATIAL, 0), (Layout.GLOBAL, True), (Layout.GLOBAL, 3.5)],
)
def test_tensor_metadata_rejects_invalid_layout_and_width(layout: Any, channels: Any) -> None:
    with pytest.raises(ConfigError, match=r"layout|channels"):
        TensorInfo(layout, channels)


def test_tensor_info_accepts_all_layouts() -> None:
    for layout in (Layout.GLOBAL, Layout.SPATIAL, Layout.TOKENS):
        info = TensorInfo(layout, 16)
        assert info.layout is layout and info.channels == 16
