"""Unit tests for core domain entities, taxonomy enums, ABCs, and Protocol ports."""

from pathlib import Path

import pytest

from mlfw.core import (
    Batch,
    DatasetInfo,
    ExperimentTracker,
    Geometry,
    InputInfo,
    Modality,
    PreprocessInfo,
    RunResult,
    SampleTransform,
    SplitStrategy,
    Stage,
    TargetInfo,
    TaskContext,
)


def test_taxonomy_enums_work_as_strings_and_closed_sets() -> None:
    assert Stage.TRAIN == "train"
    assert set(Stage) == {Stage.TRAIN, Stage.VAL, Stage.TEST}
    assert Modality.IMAGE == "image"
    assert set(Modality) == {Modality.IMAGE, Modality.TEXT}
    assert Geometry.MASK == "mask"
    assert set(Geometry) == {Geometry.NONE, Geometry.IMAGE, Geometry.MASK}


def test_target_info_derives_num_classes_and_validates_invariants() -> None:
    info = TargetInfo(name="species", class_names=("cat", "dog", "fox"))
    assert info.num_classes == 3
    assert info.geometry is Geometry.NONE
    assert info.open_set is False

    with pytest.raises(ValueError, match="does not match"):
        TargetInfo(name="species", num_classes=2, class_names=("cat", "dog", "fox"))

    with pytest.raises(ValueError, match="open_set=True"):
        TargetInfo(name="identity", open_set=True)


def test_dataset_task_and_run_entities_defaults() -> None:
    info = DatasetInfo(
        inputs={"image": InputInfo(name="image", modality=Modality.IMAGE)},
        targets={
            "species": TargetInfo(
                name="species",
                num_classes=3,
                metadata={"source_column": "label"},
            ),
        },
        preprocess={"image": PreprocessInfo(image_size=(224, 224), mean=(0.5,), std=(0.5,))},
        split_sizes={Stage.TRAIN: 80, Stage.VAL: 20},
    )
    ctx = TaskContext(task_name="species", target_info=info.targets["species"], in_features=512)
    batch = Batch(inputs={"image": "placeholder"})
    result = RunResult(run_dir=Path("outputs/exp"))

    assert info.targets["species"].metadata == {"source_column": "label"}
    assert ctx.feature_channels is None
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
        def __call__(self, sample: dict[str, object]) -> dict[str, object]:
            return sample

        def preprocess_info(self) -> PreprocessInfo | None:
            return None

    assert isinstance(CustomTransform(), SampleTransform)


@pytest.mark.parametrize("abstract_cls", [SplitStrategy, ExperimentTracker])
def test_incomplete_abc_extension_point_refuses_instantiation(abstract_cls: type[object]) -> None:
    class Incomplete(abstract_cls):  # type: ignore[valid-type, misc]
        pass

    with pytest.raises(TypeError, match="abstract method"):
        Incomplete()
