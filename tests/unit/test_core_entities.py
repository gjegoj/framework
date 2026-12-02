"""Unit tests for core domain entities and Protocol ports."""

from pathlib import Path

import pytest

from mlfw.core import (
    Batch,
    DatasetInfo,
    ExperimentTracker,
    InputInfo,
    Modality,
    PreprocessInfo,
    RunResult,
    SampleTransform,
    SplitStrategy,
    TargetInfo,
    TargetKind,
    TaskContext,
)


def test_str_enums_work_as_strings_and_enum_members() -> None:
    assert Modality.IMAGE == "image"
    assert set(Modality) == {Modality.IMAGE, Modality.TEXT}
    assert TargetKind.MULTICLASS == "multiclass"
    assert len(list(TargetKind)) == 8


def test_dataset_task_and_run_entities_defaults() -> None:
    info = DatasetInfo(
        inputs={"image": InputInfo(name="image", modality=Modality.IMAGE)},
        targets={
            "species": TargetInfo(
                name="species",
                kind=TargetKind.MULTICLASS,
                num_classes=3,
                metadata={"source_column": "label"},
            )
        },
        preprocess={"image": PreprocessInfo(image_size=(224, 224), mean=(0.5,), std=(0.5,))},
        split_sizes={"train": 80, "val": 20},
    )
    ctx = TaskContext(task_name="species", target_info=info.targets["species"], in_features=512)
    batch = Batch(inputs={"image": "placeholder"})
    result = RunResult(run_dir=Path("outputs/exp"))

    assert info.targets["species"].metadata == {"source_column": "label"}
    assert ctx.feature_channels is None
    assert batch.targets == {}
    assert result.best_checkpoint is None
    assert result.exported == {}


def test_runtime_checkable_protocols_and_abc_extension_points() -> None:
    class CustomSplit(SplitStrategy):
        def split(self, frame: object) -> dict[str, list[int]]:
            return {"train": [0], "val": [1]}

    class IncompleteSplit(SplitStrategy):
        pass

    class IncompleteTracker(ExperimentTracker):
        pass

    class CustomTransform:
        def __call__(self, sample: dict[str, object]) -> dict[str, object]:
            return sample

        def preprocess_info(self) -> PreprocessInfo | None:
            return None

    assert isinstance(CustomSplit(), SplitStrategy)
    assert isinstance(CustomTransform(), SampleTransform)
    with pytest.raises(TypeError, match="abstract method"):
        IncompleteSplit()  # type: ignore[abstract]
    with pytest.raises(TypeError, match="abstract method"):
        IncompleteTracker()  # type: ignore[abstract]
