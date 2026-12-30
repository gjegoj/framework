"""Unit tests for core domain entities, taxonomy enums, ABCs, and Protocol ports."""

from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import pytest
import torch

from mlfw.core import (
    Batch,
    BatchTransform,
    BatchTransformPipeline,
    Category,
    ConfigError,
    DataError,
    DatasetInfo,
    EvaluationResult,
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
        Category.ADAPTERS,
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


@pytest.mark.parametrize("value", [True, 0, -1, 1.5])
def test_target_info_requires_positive_integer_output_count(value: Any) -> None:
    with pytest.raises(ConfigError, match=r"age.*num_outputs"):
        TargetInfo("age", num_outputs=value)


@pytest.mark.parametrize("value", [True, 1.5])
def test_target_info_requires_integer_ignore_index(value: Any) -> None:
    with pytest.raises(ConfigError, match=r"breed.*ignore_index"):
        TargetInfo("breed", ignore_index=value)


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
        {"geometry": Geometry.MASK},
        {"value_range": (0.0, 1.0)},
    ],
)
def test_absent_target_allows_static_output_metadata(extra: dict[str, Any]) -> None:
    info = TargetInfo("carryover", has_target=False, **extra)
    assert info.has_target is False
    for key, value in extra.items():
        assert getattr(info, key) == value


@pytest.mark.parametrize(
    "extra",
    [
        {"ignore_index": 0},
        {"open_set": True},
    ],
)
def test_absent_target_rejects_training_only_metadata(extra: dict[str, Any]) -> None:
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
    evaluation = EvaluationResult()
    populated = EvaluationResult(metrics={"test/loss": 0.5}, by_source={"clinic": {"test/loss": 0.4}})

    assert info.targets["species"].num_classes == 3
    assert batch.targets == {}
    assert result.best_checkpoint is None
    assert result.by_source == {}
    assert result.exported == {}
    assert evaluation.metrics == {}
    assert evaluation.by_source == {}
    assert populated.metrics == {"test/loss": 0.5}
    assert populated.by_source == {"clinic": {"test/loss": 0.4}}


def test_split_strategy_abc_accepts_concrete_subclass() -> None:
    class CustomSplit(SplitStrategy):
        def split(self, frame: object) -> dict[str, list[int]]:
            return {Stage.TRAIN: [0], Stage.VAL: [1]}

    strategy = CustomSplit()
    assert isinstance(strategy, SplitStrategy)
    assert strategy.split([]) == {"train": [0], "val": [1]}


def test_transform_callables_accept_positional_arguments_with_any_name() -> None:
    def decode(x: Sample) -> Sample:
        return Sample(inputs={"value": int(x.inputs["value"])})

    class Double:
        def __call__(self, x: Batch) -> Batch:
            return Batch(inputs={"value": x.inputs["value"] * 2}, size=x.size)

    sample_step: SampleTransform = decode
    batch_step: BatchTransform = Double()
    sample = sample_step(Sample(inputs={"value": "3"}))
    assert batch_step(Batch(sample.inputs, size=1)).inputs == {"value": 6}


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

        def to(self, device: str) -> _Movable:
            return _Movable(f"{self.tag}@{device}")

    moved = Batch(inputs={"x": _Movable("a"), "text": ["hi"]}, meta={"id": [1]}, size=1).to("cpu")
    assert moved.inputs["x"].tag == "a@cpu"
    assert moved.inputs["text"] == ["hi"]
    assert len(moved) == moved.size == 1


def test_batch_to_moves_nested_tensors_and_preserves_metadata_and_dtypes() -> None:
    batch = Batch(
        inputs={"nested": [("image", {"pixels": torch.ones(2, 3)})]},
        targets={"label": torch.tensor([1, 255])},
        size=2,
        meta={"id": torch.tensor([10, 11])},
    )
    moved = batch.to(torch.device("meta"))
    assert moved.size == 2
    assert moved.inputs["nested"][0][0] == "image"
    pixels = moved.inputs["nested"][0][1]["pixels"]
    assert pixels.device.type == "meta" and pixels.dtype == torch.float32
    assert moved.targets["label"].device.type == "meta" and moved.targets["label"].dtype == torch.int64
    assert moved.meta is batch.meta and moved.meta["id"].device.type == "cpu"
    assert batch.targets["label"].tolist() == [1, 255]


@pytest.mark.parametrize("args, kwargs", [((torch.float16,), {}), (("cpu",), {"dtype": torch.float16})])
def test_batch_to_rejects_dtype_casts(args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
    batch = Batch(inputs={}, targets={"label": torch.tensor([1, 255])}, size=2)
    with pytest.raises(TypeError):
        batch.to(*args, **kwargs)


def test_batch_pin_memory_preserves_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Pinnable:
        def __init__(self, name: str, *, pinned: bool = False) -> None:
            self.name = name
            self.pinned = pinned

        def pin_memory(self) -> _Pinnable:
            return _Pinnable(self.name, pinned=True)

    monkeypatch.setattr(torch.Tensor, "pin_memory", torch.Tensor.clone)
    meta_item = _Pinnable("meta")
    batch = Batch(
        inputs={"nested": [("img", _Pinnable("x"))]},
        targets={"y": torch.tensor([1, 2])},
        meta={"id": meta_item},
        size=2,
    )
    pinned = batch.pin_memory()
    assert pinned.inputs["nested"][0][1].pinned is True
    assert pinned.targets["y"] is not batch.targets["y"]
    assert pinned.targets["y"].equal(batch.targets["y"])
    assert pinned.meta is batch.meta and pinned.meta["id"].pinned is False


def test_batch_pin_memory_preserves_custom_inputs() -> None:
    from typing import NamedTuple

    class _MovablePair(NamedTuple):
        first: int
        second: int

        def to(self, device: torch.device | str) -> str:
            return f"pair@{device}"

    class _PlainPair(NamedTuple):
        left: int
        right: int

    movable = _MovablePair(1, 2)
    plain = _PlainPair(3, 4)
    batch = Batch(inputs={"movable": movable, "plain": plain}, size=1)

    pinned = batch.pin_memory()
    assert isinstance(pinned.inputs["movable"], _MovablePair)
    assert pinned.inputs["movable"].to("cpu") == "pair@cpu"
    assert isinstance(pinned.inputs["plain"], _PlainPair)
    assert pinned.inputs["plain"] == plain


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
