"""Unit tests for TreeModelSummary tree rendering and private-subtree filtering."""

from __future__ import annotations

from unittest.mock import patch

import lightning
import pytest
import torch
from lightning.pytorch.callbacks import RichModelSummary
from torch import nn
from torch.utils.data import Dataset

from mlfw.callbacks import TreeModelSummary
from mlfw.callbacks.model_summary import format_summary_data, tree_names
from mlfw.core import ConfigError, DatasetInfo, ModelOutput, Sample, Stage, TargetInfo
from mlfw.tasks import ClassificationTask
from mlfw.training import TrainingData, TrainingModule


def test_tree_names_draws_hierarchy_and_preserves_row_order() -> None:
    paths = [
        "model",
        "model.heads",
        "model.heads.species",
        "model.heads.mask",
        "model.encoder",
        "model.encoder.layer1",
        "tasks",
        "tasks.species",
    ]
    assert tree_names(paths) == [
        "model",
        "├─ heads",
        "│  ├─ species",
        "│  └─ mask",
        "└─ encoder",
        "   └─ layer1",
        "tasks",
        "└─ species",
    ]


def test_format_summary_data_drops_private_root_modules_and_optional_size_columns() -> None:
    summary_data = [
        (" ", ["0", "1", "2", "3", "4"]),
        ("Name", ["model", "model.encoder", "tasks", "_metric_modules", "_metric_modules.0"]),
        ("Type", ["SmpModel", "ResNetEncoder", "ModuleDict", "ModuleList", "MetricCollection"]),
        ("Params", ["11.2 M", "11.2 M", "0", "0", "0"]),
        ("In sizes", ["?", "[1, 3, 32, 32]", "?", "?", "?"]),
        ("Out sizes", ["?", "[1, 64]", "?", "?", "?"]),
    ]
    with_sizes = dict(format_summary_data(summary_data, show_sizes=True))
    assert with_sizes[" "] == ["0", "1", "2"]
    assert with_sizes["Name"] == ["model", "└─ encoder", "tasks"]
    assert with_sizes["In sizes"] == ["?", "[1, 3, 32, 32]", "?"]
    assert with_sizes["Out sizes"] == ["?", "[1, 64]", "?"]

    without_sizes = dict(format_summary_data(summary_data, show_sizes=False))
    assert "In sizes" not in without_sizes
    assert "Out sizes" not in without_sizes
    assert without_sizes["Name"] == ["model", "└─ encoder", "tasks"]


def test_tree_model_summary_validates_arguments_and_sets_defaults() -> None:
    default_cb = TreeModelSummary()
    assert default_cb._max_depth == 3
    assert default_cb._summarize_kwargs["show_sizes"] is False
    assert default_cb._summarize_kwargs["header_style"] == "bold #61afef"

    full_cb = TreeModelSummary(max_depth=-1, show_sizes=True, header_style="bold green")
    assert full_cb._max_depth == -1
    assert full_cb._summarize_kwargs["show_sizes"] is True
    assert full_cb._summarize_kwargs["header_style"] == "bold green"

    for bad_depth in (-2, True, False, 1.5, "3"):
        with pytest.raises(ConfigError, match=r"TreeModelSummary\.max_depth"):
            TreeModelSummary(max_depth=bad_depth)  # type: ignore[arg-type]

    with pytest.raises(ConfigError, match=r"TreeModelSummary\.show_sizes"):
        TreeModelSummary(show_sizes="no")  # type: ignore[arg-type]


def test_tree_model_summary_profiles_flops_from_datamodule_and_clears_example_input() -> None:
    class _ToyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(4, 2)

        def forward(self, inputs: dict[str, torch.Tensor]) -> ModelOutput:
            return ModelOutput(outputs={"label": self.fc(inputs["x"])})

    class _ToyDataset(Dataset[Sample]):
        def __len__(self) -> int:
            return 2

        def __getitem__(self, index: int) -> Sample:
            del index
            return Sample(inputs={"x": torch.ones(4)}, targets={"label": torch.tensor(0)})

    task = ClassificationTask(TargetInfo("label", classes=("a", "b")))
    task.set_loss(nn.CrossEntropyLoss())
    module = TrainingModule(
        model=_ToyModel(),
        tasks={"label": task},
        optimizer_factory=lambda params: torch.optim.SGD(params, lr=0.1),
    )
    data = TrainingData(
        {Stage.TRAIN: _ToyDataset(), Stage.VAL: _ToyDataset()},
        info=DatasetInfo(inputs={}, targets={}, split_sizes={Stage.TRAIN: 2, Stage.VAL: 2}),
        batch_size=2,
        num_workers=0,
    )
    cb = TreeModelSummary(max_depth=3, show_sizes=False)
    trainer = lightning.Trainer(
        max_epochs=1,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[cb],
    )

    captured: dict[str, object] = {}

    def _capture(summary_data: list[tuple[str, list[str]]], *args: object, **kwargs: object) -> None:
        del kwargs
        captured["headers"] = [header for header, _ in summary_data]
        captured["total_flops"] = args[4]

    with patch.object(RichModelSummary, "summarize", side_effect=_capture):
        trainer.fit(module, datamodule=data)

    assert module.example_input_array is None
    assert captured["total_flops"] == 16  # 1x4 @ 4x2 linear = 16 FLOPs
    headers = captured["headers"]
    assert isinstance(headers, list)
    assert "FLOPs" in headers
    assert "In sizes" not in headers
    assert "Out sizes" not in headers
