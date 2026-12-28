"""Unit tests for the SampleGrid callback."""

from __future__ import annotations

import base64
import io
import json
import random
import re
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
import torch
from lightning import LightningModule, Trainer
from PIL import Image as PILImage
from torch import Tensor, nn
from torch.nn import functional

from mlfw.callbacks.samples import ImageNormalization, SampleGrid, TaskPreview
from mlfw.core import Batch, ConfigError, HtmlTracker, Layout, ModelOutput, Stage, TargetInfo, TensorInfo
from mlfw.core.ports import ExperimentTracker
from mlfw.tasks.base import Task, TaskResult


class _FakeHtmlLogger(HtmlTracker):
    def __init__(self, *, fail: bool = False) -> None:
        self.pages: list[tuple[str, str, str, int]] = []
        self.fail = fail

    def log_html(self, title: str, series: str, html: str, *, step: int) -> None:
        if self.fail:
            raise RuntimeError("upload boom")
        self.pages.append((title, series, html, step))


class _FakeTracker(ExperimentTracker):
    def start(self, config: Any) -> None:
        pass

    def log_scalar(self, key: str, value: float, *, step: int, class_series: tuple[str, str] | None = None) -> None:
        pass

    def log_curve(self, title: str, series: str, curve: Any, *, step: int) -> None:
        pass

    def log_matrix(self, title: str, matrix: Any, *, step: int) -> None:
        pass

    def finish(self, *, failed: bool) -> None:
        pass


class _FakeModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.next_output: ModelOutput | None = None

    def forward(self, inputs: Any) -> ModelOutput:
        del inputs
        assert self.next_output is not None
        return self.next_output


class _FakeModule(LightningModule):
    def __init__(self) -> None:
        super().__init__()
        self.model = _FakeModel()

    def run_step(self, batch: Batch, output: ModelOutput) -> None:
        self.model.next_output = output
        self.model(batch.inputs)


class _FakeTrainer:
    def __init__(
        self,
        loggers: list[Any],
        *,
        global_rank: int = 0,
        sanity_checking: bool = False,
        num_batches: int = 1,
        current_epoch: int = 0,
    ) -> None:
        self.loggers = loggers
        self.global_rank = global_rank
        self.sanity_checking = sanity_checking
        self.num_training_batches = num_batches
        self.num_val_batches = [num_batches]
        self.num_test_batches = [num_batches]
        self.current_epoch = current_epoch


def _parse_payload(html_doc: str) -> dict[str, Any]:
    match = re.search(r'<script id="mlviz-data" type="application/json">(.*?)</script>', html_doc, re.DOTALL)
    assert match is not None
    payload: dict[str, Any] = json.loads(match.group(1))
    return payload


def _decode_data_uri(uri: str) -> np.ndarray[Any, Any]:
    _header, encoded = uri.split(",", 1)
    with PILImage.open(io.BytesIO(base64.b64decode(encoded))) as img:
        return np.asarray(img.convert("RGB"))


def test_sample_grid_validation_errors() -> None:
    with pytest.raises(ConfigError, match="num_images"):
        SampleGrid(num_images=0)
    with pytest.raises(ConfigError, match="every_n_epochs"):
        SampleGrid(every_n_epochs=0)
    with pytest.raises(ConfigError, match="batch_index"):
        SampleGrid(batch_index=-1)
    with pytest.raises(ConfigError, match="batch_index"):
        SampleGrid(batch_index="foo")  # type: ignore[arg-type]
    with pytest.raises(ConfigError, match="batch_index"):
        SampleGrid(batch_index=True)
    with pytest.raises(ConfigError, match="title"):
        SampleGrid(title="   ")
    with pytest.raises(ConfigError, match="stages"):
        SampleGrid(stages=[])
    with pytest.raises(ConfigError, match="unknown stage"):
        SampleGrid(stages=["predict"])
    with pytest.raises(ConfigError, match="duplicate"):
        SampleGrid(stages=["val", "val"])
    with pytest.raises(ConfigError, match="max_side"):
        SampleGrid(max_side=0)
    with pytest.raises(ConfigError, match="image_format"):
        SampleGrid(image_format="gif")  # type: ignore[arg-type]
    with pytest.raises(ConfigError, match="image_quality"):
        SampleGrid(image_quality=101)


def test_sample_grid_renders_all_seven_task_families_and_denormalizes(tmp_path: Path) -> None:
    logger = _FakeHtmlLogger()
    trainer: Any = _FakeTrainer([logger], current_epoch=2)
    module = _FakeModule()

    raw_pixels = torch.full((2, 3, 8, 8), 128.0)
    raw_pixels[0, 0] = 0.0
    raw_pixels[1, 2] = 255.0
    norm_images = (raw_pixels / 255.0 - 0.5) / 0.25

    batch = Batch(
        inputs={"image": norm_images},
        size=2,
        targets={
            "species": torch.tensor([0, 255]),
            "is_pet": torch.tensor([1, 0]),
            "attrs": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
            "mask": torch.tensor(
                [
                    [[0, 1, 255, 1], [0, 1, 255, 1], [0, 0, 0, 0], [0, 0, 0, 0]],
                    [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
                ]
            ),
            "fg": torch.tensor(
                [
                    [[0, 1, 255, 1], [0, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
                    [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
                ]
            ),
            "age": torch.tensor([3.0, 7.0]),
            "coords": torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
        },
        meta={"index": [10, 20], "img_path": ["a.jpg", "https://example.com/b.jpg"]},
    )

    seg_probs = torch.zeros(2, 2, 4, 4)
    seg_probs[0, 1, 0, 1] = 1.0
    seg_probs[0, 0] = 0.2
    seg_probs[1, 0] = 1.0

    fg_probs = torch.zeros(2, 1, 4, 4)
    fg_probs[0, 0, 0, 1] = 0.9

    output = ModelOutput(
        outputs={
            "species": torch.tensor([[0.1, 0.9], [0.8, 0.2]]),
            "is_pet": torch.tensor([[0.85], [0.1]]),
            "attrs": torch.tensor([[0.9, 0.8], [0.1, 0.2]]),
            "mask": seg_probs,
            "fg": fg_probs,
            "age": torch.tensor([[4.0], [5.0]]),
            "coords": torch.tensor([[1.5, 1.0], [3.0, 6.0]]),
            "ignored_embedding": torch.randn(2, 8),
        }
    )

    sources_by_idx = {10: str(tmp_path / "a.jpg"), 20: "https://example.com/b.jpg"}
    grid = SampleGrid(num_images=2, every_n_epochs=1, batch_index=0, stages=("val",), title="demo")
    grid.attach(
        image_input="image",
        source_resolvers={Stage.VAL: sources_by_idx.get},
        normalizations={Stage.VAL: ImageNormalization(mean=(0.5, 0.5, 0.5), std=(0.25, 0.25, 0.25))},
        tasks=(
            TaskPreview("species", "classification", lambda x: x, classes=("cat", "dog"), ignore_index=255),
            TaskPreview("is_pet", "binary_classification", lambda x: x, classes=("no", "yes")),
            TaskPreview("attrs", "multilabel", lambda x: x, classes=("indoor", "outdoor")),
            TaskPreview("mask", "segmentation", lambda x: x, classes=("bg", "pet"), ignore_index=255),
            TaskPreview("fg", "binary_segmentation", lambda x: x, classes=("bg", "pet"), ignore_index=255),
            TaskPreview("age", "regression", lambda x: x),
            TaskPreview("coords", "regression", lambda x: x),
        ),
        skipped_tasks=("ignored_embedding",),
    )

    grid.on_validation_epoch_start(trainer, module)
    grid.on_validation_batch_start(trainer, module, batch, batch_idx=0)
    module.run_step(batch, output)
    grid.on_validation_batch_end(trainer, module, None, batch, batch_idx=0)

    assert len(logger.pages) == 1
    title, series, html_doc, step = logger.pages[0]
    assert title == "demo/val"
    assert series == "val"
    assert step == 2
    payload = _parse_payload(html_doc)
    assert payload["sample_count"] == 2

    s0, s1 = payload["samples"]
    assert s0["id"] == "#10"
    assert s0["source"] == str(tmp_path / "a.jpg")
    assert s1["source"] == "https://example.com/b.jpg"
    assert "mistake" in s0["tags"]
    assert s0["metadata"]["species/correct"] is False
    assert "species/correct" not in s1["metadata"]
    assert s0["metadata"]["is_pet/correct"] is True
    assert s0["metadata"]["attrs/correct"] is False
    assert s1["metadata"]["attrs/correct"] is False
    assert s0["metadata"]["age/mae"] == pytest.approx(1.0)
    assert s1["metadata"]["coords/mae"] == pytest.approx(1.0)
    assert s1["metadata"]["fg/iou"] is None
    assert s1["metadata_display"]["fg/iou"] == "NaN"
    assert s0["metadata"]["mask/iou"] is not None

    s1_attrs_pred = [b for b in s1["badges"] if b["field"] == "attrs/pred"]
    assert len(s1_attrs_pred) == 1
    assert s1_attrs_pred[0]["kind"] == "empty"
    assert s1_attrs_pred[0]["text"] == "none"

    s0_coords_pred = [b["text"] for b in s0["badges"] if b["field"] == "coords/pred"]
    assert s0_coords_pred == ["y0: 1.5", "y1: 1"]


def test_sample_grid_handles_soft_targets_multiview_and_grayscale() -> None:
    logger = _FakeHtmlLogger()
    trainer: Any = _FakeTrainer([logger])
    module = _FakeModule()

    batch = Batch(
        inputs={"image": torch.full((1, 2, 1, 6, 6), 0.5)},
        size=1,
        targets={
            "cls": torch.tensor([[0.2, 0.8]]),
            "bin": torch.tensor([[0.9, 0.1]]),
        },
    )
    output = ModelOutput(outputs={"cls": torch.tensor([[0.1, 0.9]]), "bin": torch.tensor([[0.2]])})

    grid = SampleGrid(num_images=4, every_n_epochs=1, stages=("train",))
    grid.attach(
        image_input="image",
        tasks=(
            TaskPreview("cls", "classification", lambda x: x, classes=("a", "b")),
            TaskPreview("bin", "binary_classification", lambda x: x, classes=("neg", "pos")),
        ),
    )
    grid.on_train_epoch_start(trainer, module)
    grid.on_train_batch_start(trainer, module, batch, batch_idx=0)
    module.run_step(batch, output)
    grid.on_train_batch_end(trainer, module, None, batch, batch_idx=0)

    payload = _parse_payload(logger.pages[0][2])
    sample = payload["samples"][0]
    assert sample["width"] == 6 and sample["height"] == 6
    assert "cls/correct" not in sample["metadata"]
    assert "bin/correct" not in sample["metadata"]
    gt_cls = next(b for b in sample["badges"] if b["field"] == "cls/gt")
    assert gt_cls["text"] == "b" and gt_cls["confidence"] == pytest.approx(0.8)


def test_two_sample_grids_share_step_detach_and_cleanup_hooks() -> None:
    logger = _FakeHtmlLogger()
    trainer: Any = _FakeTrainer([logger])
    module = _FakeModule()
    batch = Batch(inputs={"image": torch.zeros(2, 3, 4, 4)}, size=2, targets={"cls": torch.tensor([0, 1])})

    logits = torch.tensor([[2.0, 0.1], [0.2, 1.5]], requires_grad=True)
    output = ModelOutput(outputs={"cls": logits * 1.0})

    grid_a = SampleGrid(num_images=2, every_n_epochs=1, stages=("train",), title="a")
    grid_b = SampleGrid(num_images=1, every_n_epochs=1, stages=("train",), title="b")
    for grid in (grid_a, grid_b):
        grid.attach(
            image_input="image",
            tasks=(TaskPreview("cls", "classification", lambda x: x.softmax(dim=-1), classes=("a", "b")),),
        )
        grid.on_train_epoch_start(trainer, module)
        grid.on_train_batch_start(trainer, module, batch, 0)

    assert len(module.model._forward_hooks) == 2
    module.run_step(batch, output)
    # Both one-shot hooks remove themselves immediately inside forward(), before backward().
    assert len(module.model._forward_hooks) == 0

    grid_a.on_train_batch_end(trainer, module, None, batch, 0)
    grid_b.on_train_batch_end(trainer, module, None, batch, 0)
    assert [(t, s) for t, s, _h, _step in logger.pages] == [("a/train", "train"), ("b/train", "train")]
    assert _parse_payload(logger.pages[0][2])["sample_count"] == 2
    assert _parse_payload(logger.pages[1][2])["sample_count"] == 1

    # on_exception cleans up armed hooks that never fired.
    grid_a.on_train_epoch_start(trainer, module)
    grid_a.on_train_batch_start(trainer, module, batch, 0)
    assert len(module.model._forward_hooks) == 1
    grid_a.on_exception(trainer, module, RuntimeError("boom"))
    assert len(module.model._forward_hooks) == 0


def test_sample_grid_cadence_rank_zero_sanity_and_error_isolation(caplog: pytest.LogCaptureFixture) -> None:
    logger = _FakeHtmlLogger()
    module = _FakeModule()
    batch = Batch(inputs={"image": torch.zeros(1, 3, 4, 4)}, size=1, targets={"cls": torch.tensor([0])})
    output = ModelOutput(outputs={"cls": torch.tensor([[1.0, 0.0]])})

    grid = SampleGrid(num_images=1, every_n_epochs=2, batch_index=0, stages=("val",))
    grid.attach(
        image_input="image",
        tasks=(TaskPreview("cls", "classification", lambda x: x, classes=("a", "b")),),
    )

    sanity_trainer: Any = _FakeTrainer([logger], sanity_checking=True)
    grid.on_validation_epoch_start(sanity_trainer, module)
    grid.on_validation_batch_start(sanity_trainer, module, batch, 0)
    module.run_step(batch, output)
    grid.on_validation_batch_end(sanity_trainer, module, None, batch, 0)
    assert logger.pages == []

    rank1_trainer: Any = _FakeTrainer([logger], global_rank=1)
    rank1_grid = SampleGrid(num_images=1, every_n_epochs=1, batch_index=0, stages=("val",))
    rank1_grid.attach(
        image_input="image", tasks=(TaskPreview("cls", "classification", lambda x: x, classes=("a", "b")),)
    )
    rank1_grid.on_validation_epoch_start(rank1_trainer, module)
    rank1_grid.on_validation_batch_start(rank1_trainer, module, batch, 0)
    module.run_step(batch, output)
    rank1_grid.on_validation_batch_end(rank1_trainer, module, None, batch, 0)
    assert logger.pages == []

    trainer: Any = _FakeTrainer([logger])
    for epoch_expected in (1, 1, 2):
        grid.on_validation_epoch_start(trainer, module)
        grid.on_validation_batch_start(trainer, module, batch, 0)
        module.run_step(batch, output)
        grid.on_validation_batch_end(trainer, module, None, batch, 0)
        assert len(logger.pages) == epoch_expected

    bad_batch = Batch(inputs={"image": torch.zeros(1, 2, 4, 4)}, size=1, targets={"cls": torch.tensor([0])})
    with caplog.at_level("WARNING"):
        for _ in range(4):
            grid.on_validation_epoch_start(trainer, module)
            grid.on_validation_batch_start(trainer, module, bad_batch, 0)
            module.run_step(bad_batch, output)
            grid.on_validation_batch_end(trainer, module, None, bad_batch, 0)
    warnings = [rec.message for rec in caplog.records if "SampleGrid failed on val" in rec.message]
    assert len(warnings) == 1
    assert isinstance(Trainer, type)


def test_custom_task_preview_kind_is_discovered_declaratively(tmp_path: Path) -> None:
    from unit.pipeline.test_build import make_config

    from mlfw.config import ComponentConfig
    from mlfw.core import Category, ComponentCatalog
    from mlfw.pipeline import load_builtin_packages
    from mlfw.pipeline.callbacks import build_callbacks

    class CustomRegressionTask(Task):
        preview_kind: ClassVar[str | None] = "regression"

        @property
        def output_info(self) -> TensorInfo:
            return TensorInfo(Layout.GLOBAL, 1)

        def compute_loss(self, model_output: ModelOutput, batch: Batch, stage: Stage) -> TaskResult:
            del model_output, batch, stage
            return TaskResult(loss=torch.tensor(0.0))

        def predict(self, output: Tensor) -> Tensor:
            return output

    class _DummyHtmlTracker(_FakeTracker, HtmlTracker):
        def log_html(self, title: str, series: str, html: str, *, step: int) -> None:
            pass

    catalog = load_builtin_packages(ComponentCatalog())
    config = make_config(tmp_path)
    config.callbacks["samples"] = ComponentConfig(target="samples")
    config.tracking = {"html": ComponentConfig(target="dummy")}
    catalog.registry(Category.TRACKING).register("dummy")(_DummyHtmlTracker)

    task = CustomRegressionTask(TargetInfo(name="score", num_outputs=1))
    callbacks = build_callbacks(
        config,
        catalog,
        model=nn.Module(),  # type: ignore[arg-type]
        tasks={"score": task},
        has_test=False,
        trackers={"html": _DummyHtmlTracker()},
    )
    grid = next(cb for cb in callbacks if isinstance(cb, SampleGrid))
    assert len(grid._tasks) == 1
    assert grid._tasks[0].name == "score"
    assert grid._tasks[0].kind == "regression"


def test_sample_grid_random_batch_index_is_reproducible_and_isolated(tmp_path: Path) -> None:
    from unit.pipeline.test_build import make_config

    from mlfw.config import ComponentConfig
    from mlfw.core import Category, ComponentCatalog
    from mlfw.pipeline import load_builtin_packages
    from mlfw.pipeline.callbacks import build_callbacks

    def collect_indices(seed: int, epochs: int = 6, num_batches: int = 10) -> list[int]:
        grid = SampleGrid(num_images=1, every_n_epochs=1, batch_index="random", stages=("val",))
        grid.attach(
            image_input="image",
            tasks=(TaskPreview("cls", "classification", lambda x: x, classes=("a", "b")),),
            seed=seed,
        )
        trainer: Any = _FakeTrainer([], num_batches=num_batches)
        module = _FakeModule()
        chosen: list[int] = []
        for _ in range(epochs):
            grid.on_validation_epoch_start(trainer, module)
            matching = [idx for idx in range(num_batches) if grid._should_capture(trainer, Stage.VAL, idx)]
            assert len(matching) == 1
            chosen.append(matching[0])
        return chosen

    random.seed(123)
    torch.manual_seed(123)
    py_state_before = random.getstate()
    torch_state_before = torch.random.get_rng_state()

    run_a = collect_indices(seed=42)
    run_b = collect_indices(seed=42)
    other_seed = collect_indices(seed=99)

    assert run_a == run_b
    assert len(set(run_a)) > 1
    assert other_seed != run_a
    # Global RNG states must remain untouched.
    assert random.getstate() == py_state_before
    assert torch.equal(torch.random.get_rng_state(), torch_state_before)

    # build_callbacks automatically wires config.run.seed into SampleGrid.
    class _DummyHtmlTracker(_FakeTracker, HtmlTracker):
        def log_html(self, title: str, series: str, html: str, *, step: int) -> None:
            pass

    catalog = load_builtin_packages(ComponentCatalog())
    config = make_config(tmp_path)
    config.run.seed = 777
    config.callbacks["samples"] = ComponentConfig(target="samples", batch_index="random")
    config.tracking = {"html": ComponentConfig(target="dummy")}
    catalog.registry(Category.TRACKING).register("dummy")(_DummyHtmlTracker)
    callbacks = build_callbacks(
        config,
        catalog,
        model=nn.Module(),  # type: ignore[arg-type]
        tasks={},
        has_test=False,
        trackers={"html": _DummyHtmlTracker()},
    )
    grid = next(cb for cb in callbacks if isinstance(cb, SampleGrid))
    assert grid._seed == 777


def test_sample_grid_requires_html_tracker_in_build_callbacks(tmp_path: Path) -> None:
    from unit.pipeline.test_build import make_config

    from mlfw.config import ComponentConfig
    from mlfw.core import Category, ComponentCatalog
    from mlfw.pipeline import load_builtin_packages
    from mlfw.pipeline.build import build_experiment

    catalog = load_builtin_packages(ComponentCatalog())
    catalog.registry(Category.TRACKING).register("plain")(_FakeTracker)
    config = make_config(tmp_path)
    config.tracking = {"plain": ComponentConfig(target="plain")}
    config.callbacks["samples"] = ComponentConfig(target="samples")

    with pytest.raises(ConfigError, match="HTML rendering"):
        build_experiment(config, catalog=catalog)


def test_sample_grid_clones_logits_against_inplace_predict() -> None:
    logger = _FakeHtmlLogger()
    trainer: Any = _FakeTrainer([logger])
    module = _FakeModule()
    batch = Batch(inputs={"image": torch.zeros(2, 3, 4, 4)}, size=2, targets={"bin": torch.tensor([0.0, 1.0])})

    def run_once(*, with_grid: bool) -> tuple[Tensor, float, Tensor]:
        logits = torch.tensor([[-2.0], [2.0]], requires_grad=True)
        grid = SampleGrid(num_images=1, every_n_epochs=1, stages=("train",))
        grid.attach(
            image_input="image",
            tasks=(TaskPreview("bin", "binary_classification", lambda x: x.sigmoid_(), classes=("neg", "pos")),),
        )
        if with_grid:
            grid.on_train_epoch_start(trainer, module)
            grid.on_train_batch_start(trainer, module, batch, 0)
        output = ModelOutput(outputs={"bin": logits})
        module.run_step(batch, output)
        recorded = output.outputs["bin"].detach().clone()
        loss = functional.binary_cross_entropy_with_logits(output.outputs["bin"].squeeze(1), batch.targets["bin"])
        loss.backward()
        if with_grid:
            grid.on_train_batch_end(trainer, module, None, batch, 0)
        assert logits.grad is not None
        return recorded, float(loss.detach()), logits.grad.detach().clone()

    base_logits, base_loss, base_grad = run_once(with_grid=False)
    grid_logits, grid_loss, grid_grad = run_once(with_grid=True)
    assert torch.equal(grid_logits, base_logits)
    assert grid_loss == pytest.approx(base_loss)
    assert torch.allclose(grid_grad, base_grad)


def test_sample_grid_skips_zeroed_soft_mixup_rows() -> None:
    logger = _FakeHtmlLogger()
    trainer: Any = _FakeTrainer([logger])
    module = _FakeModule()
    batch = Batch(
        inputs={"image": torch.zeros(2, 3, 4, 4)},
        size=2,
        targets={
            "cls": torch.tensor([[0.0, 0.0], [0.0, 1.0]]),
            "bin": torch.tensor([[0.0, 0.0], [0.0, 1.0]]),
        },
    )
    output = ModelOutput(
        outputs={
            "cls": torch.tensor([[0.8, 0.2], [0.1, 0.9]]),
            "bin": torch.tensor([[0.3], [0.8]]),
        }
    )
    grid = SampleGrid(num_images=2, every_n_epochs=1, stages=("train",))
    grid.attach(
        image_input="image",
        tasks=(
            TaskPreview("cls", "classification", lambda x: x, classes=("cat", "dog")),
            TaskPreview("bin", "binary_classification", lambda x: x, classes=("neg", "pos")),
        ),
    )
    grid.on_train_epoch_start(trainer, module)
    grid.on_train_batch_start(trainer, module, batch, 0)
    module.run_step(batch, output)
    grid.on_train_batch_end(trainer, module, None, batch, 0)

    s0, s1 = _parse_payload(logger.pages[0][2])["samples"]
    assert {b["field"] for b in s0["badges"]} == {"cls/pred", "bin/pred"}
    assert s0["metadata"] == {}
    assert {b["field"] for b in s1["badges"]} == {"cls/gt", "cls/pred", "bin/gt", "bin/pred"}


def test_sample_grid_matches_torchmetrics_at_half_threshold() -> None:
    logger = _FakeHtmlLogger()
    trainer: Any = _FakeTrainer([logger])
    module = _FakeModule()
    batch = Batch(
        inputs={"image": torch.zeros(2, 3, 2, 2)},
        size=2,
        targets={
            "bin": torch.tensor([0, 0]),
            "bin_soft": torch.tensor([[0.5, 0.5], [0.5, 0.5]]),
            "bin_float": torch.tensor([0.5, 0.5]),
            "ml": torch.tensor([[0.0, 0.0], [0.0, 0.0]]),
            "fg": torch.tensor([[[1, 0], [0, 0]], [[1, 0], [0, 0]]]),
        },
    )
    fg_logits = torch.tensor([[[[5.0, 0.0], [0.0, 0.0]]], [[[5.0, 0.0], [0.0, 0.0]]]])
    output = ModelOutput(
        outputs={
            "bin": torch.tensor([[0.0], [0.0]]),
            "bin_soft": torch.tensor([[0.0], [0.0]]),
            "bin_float": torch.tensor([[2.0], [2.0]]),
            "ml": torch.tensor([[0.0, 0.0], [0.0, 0.0]]),
            "fg": fg_logits,
        }
    )
    grid = SampleGrid(num_images=2, every_n_epochs=1, stages=("val",))
    grid.attach(
        image_input="image",
        tasks=(
            TaskPreview("bin", "binary_classification", lambda x: x.sigmoid(), classes=("neg", "pos")),
            TaskPreview("bin_soft", "binary_classification", lambda x: x.sigmoid(), classes=("neg", "pos")),
            TaskPreview("bin_float", "binary_classification", lambda x: x.sigmoid(), classes=("neg", "pos")),
            TaskPreview("ml", "multilabel", lambda x: x.sigmoid(), classes=("a", "b")),
            TaskPreview("fg", "binary_segmentation", lambda x: x.sigmoid(), classes=("bg", "pet")),
        ),
    )
    grid.on_validation_epoch_start(trainer, module)
    grid.on_validation_batch_start(trainer, module, batch, 0)
    module.run_step(batch, output)
    grid.on_validation_batch_end(trainer, module, None, batch, 0)

    s0 = _parse_payload(logger.pages[0][2])["samples"][0]
    assert s0["metadata"]["bin/correct"] is True
    assert s0["metadata"]["ml/correct"] is True
    assert s0["metadata"]["fg/iou"] == pytest.approx(1.0)
    assert "mistake" not in s0["tags"]
    bin_soft_gt = next(b for b in s0["badges"] if b["field"] == "bin_soft/gt")
    bin_float_gt = next(b for b in s0["badges"] if b["field"] == "bin_float/gt")
    assert bin_soft_gt["text"] == "pos"
    assert bin_float_gt["text"] == "pos"


def test_sample_grid_denormalizes_all_albumentations_chains() -> None:
    import albumentations
    from albumentations.pytorch import ToTensorV2

    cases = [
        (
            "rgb_255",
            np.full((4, 4, 3), 233, dtype=np.uint8),
            albumentations.Compose([albumentations.Normalize(max_pixel_value=255.0), ToTensorV2()]),
            (233, 233, 233),
        ),
        (
            "rgb_float_1",
            np.full((4, 4, 3), 233, dtype=np.uint8),
            albumentations.Compose(
                [albumentations.ToFloat(max_value=255.0), albumentations.Normalize(max_pixel_value=1.0), ToTensorV2()]
            ),
            (233, 233, 233),
        ),
        (
            "gray_255",
            np.full((4, 4), 128, dtype=np.uint8),
            albumentations.Compose([albumentations.Normalize(max_pixel_value=255.0), ToTensorV2()]),
            (128, 128, 128),
        ),
    ]
    for label, pixels, compose, expected_rgb in cases:
        transformed = compose(image=pixels)["image"].unsqueeze(0)
        norm_step = next(step for step in compose.transforms if isinstance(step, albumentations.Normalize))
        mean = tuple(float(v) for v in norm_step.mean)  # type: ignore[union-attr]
        std = tuple(float(v) for v in norm_step.std)  # type: ignore[union-attr]

        logger = _FakeHtmlLogger()
        trainer: Any = _FakeTrainer([logger])
        module = _FakeModule()
        batch = Batch(inputs={"image": transformed}, size=1, targets={"cls": torch.tensor([0])})
        output = ModelOutput(outputs={"cls": torch.tensor([[1.0, 0.0]])})

        grid = SampleGrid(num_images=1, every_n_epochs=1, stages=("val",), image_format="png")
        grid.attach(
            image_input="image",
            normalizations={Stage.VAL: ImageNormalization(mean=mean, std=std)},
            tasks=(TaskPreview("cls", "classification", lambda x: x, classes=("a", "b")),),
        )
        grid.on_validation_epoch_start(trainer, module)
        grid.on_validation_batch_start(trainer, module, batch, 0)
        module.run_step(batch, output)
        grid.on_validation_batch_end(trainer, module, None, batch, 0)

        decoded = _decode_data_uri(_parse_payload(logger.pages[0][2])["samples"][0]["photo_uri"])
        assert tuple(int(v) for v in decoded[0, 0]) == expected_rgb, label


def test_sample_grid_marks_non_finite_predictions_without_poisoning_siblings() -> None:
    logger = _FakeHtmlLogger()
    trainer: Any = _FakeTrainer([logger])
    module = _FakeModule()
    batch = Batch(
        inputs={"image": torch.zeros(1, 3, 2, 2)},
        size=1,
        targets={
            "seg": torch.zeros(1, 2, 2, dtype=torch.long),
            "ml": torch.zeros(1, 2),
            "cls": torch.tensor([1]),
        },
    )
    output = ModelOutput(
        outputs={
            "seg": torch.full((1, 2, 2, 2), float("nan")),
            "ml": torch.full((1, 2), float("nan")),
            "cls": torch.tensor([[0.1, 0.9]]),
        }
    )
    grid = SampleGrid(num_images=1, every_n_epochs=1, stages=("val",))
    grid.attach(
        image_input="image",
        tasks=(
            TaskPreview("seg", "segmentation", lambda x: x, classes=("bg", "pet")),
            TaskPreview("ml", "multilabel", lambda x: x, classes=("a", "b")),
            TaskPreview("cls", "classification", lambda x: x, classes=("cat", "dog")),
        ),
    )
    grid.on_validation_epoch_start(trainer, module)
    grid.on_validation_batch_start(trainer, module, batch, 0)
    module.run_step(batch, output)
    grid.on_validation_batch_end(trainer, module, None, batch, 0)

    sample = _parse_payload(logger.pages[0][2])["samples"][0]
    assert sample["metadata"]["seg/non_finite"] is True
    assert sample["metadata"]["ml/non_finite"] is True
    assert "seg/iou" not in sample["metadata"]
    assert "ml/correct" not in sample["metadata"]
    assert "non-finite" in sample["tags"]
    assert sample["metadata"]["cls/correct"] is True
    assert {b["field"] for b in sample["badges"]} == {"cls/gt", "cls/pred"}


def test_sample_grid_state_dict_and_key() -> None:
    grid = SampleGrid(num_images=1, every_n_epochs=2, batch_index="random", stages=("train", "val"))
    grid.attach(image_input="image", state_name="preview_a", seed=42)
    other = SampleGrid(num_images=1, every_n_epochs=2, batch_index="random", stages=("train", "val"))
    other.attach(image_input="image", state_name="preview_b", seed=42)
    assert grid.state_key != other.state_key

    trainer: Any = _FakeTrainer([], num_batches=5)
    module = _FakeModule()
    grid.on_validation_epoch_start(trainer, module)
    saved = grid.state_dict()
    assert saved == {"stage_epochs": {"train": 0, "val": 1}}

    restored = SampleGrid(num_images=1, every_n_epochs=2, batch_index="random", stages=("train", "val"))
    restored.attach(image_input="image", state_name="preview_a", seed=42)
    restored.load_state_dict(saved)
    assert restored._stage_epochs == {Stage.TRAIN: 0, Stage.VAL: 1}


def test_sample_grid_rejects_unknown_preview_kind_and_warns_ambiguous_model(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from unit.pipeline.test_build import make_config

    from mlfw.config import ComponentConfig
    from mlfw.core import Category, ComponentCatalog, DatasetInfo, InputInfo, Modality
    from mlfw.data import PreparedData
    from mlfw.pipeline import load_builtin_packages
    from mlfw.pipeline.callbacks import build_callbacks

    class _TypoTask(Task):
        preview_kind: ClassVar[str | None] = "unknown_kind"

        @property
        def output_info(self) -> TensorInfo:
            return TensorInfo(Layout.GLOBAL, 1)

        def compute_loss(self, model_output: ModelOutput, batch: Batch, stage: Stage) -> TaskResult:
            del model_output, batch, stage
            return TaskResult(loss=torch.tensor(0.0))

        def predict(self, output: Tensor) -> Tensor:
            return output

    class _DummyHtmlTracker(_FakeTracker, HtmlTracker):
        def log_html(self, title: str, series: str, html: str, *, step: int) -> None:
            pass

    catalog = load_builtin_packages(ComponentCatalog())
    config = make_config(tmp_path)
    config.callbacks["samples"] = ComponentConfig(target="samples")
    config.tracking = {"html": ComponentConfig(target="dummy")}
    catalog.registry(Category.TRACKING).register("dummy")(_DummyHtmlTracker)

    with pytest.raises(ConfigError, match="unknown_kind"):
        build_callbacks(
            config,
            catalog,
            model=nn.Module(),  # type: ignore[arg-type]
            tasks={"t": _TypoTask(TargetInfo(name="t", num_outputs=1))},
            has_test=False,
            trackers={"html": _DummyHtmlTracker()},
        )

    prepared = PreparedData(
        datasets={},
        info=DatasetInfo(
            inputs={
                "left": InputInfo(name="left", modality=Modality.IMAGE),
                "right": InputInfo(name="right", modality=Modality.IMAGE),
            },
            targets={},
            split_sizes={},
        ),
    )
    with caplog.at_level("WARNING", logger="mlfw.pipeline.callbacks"):
        callbacks = build_callbacks(
            config,
            catalog,
            model=nn.Module(),  # type: ignore[arg-type]
            tasks={},
            has_test=False,
            trackers={"html": _DummyHtmlTracker()},
            prepared=prepared,
        )
    grid = next(cb for cb in callbacks if isinstance(cb, SampleGrid))
    assert grid._image_input is None
    assert "ambiguous image inputs" in caplog.text


def test_sample_grid_populates_source_metadata_when_configured() -> None:
    from mlfw.callbacks.samples import _build_dataset, _CapturedTask
    from mlfw.data import SOURCE_COLUMN

    task = TaskPreview(
        name="cls",
        kind="classification",
        predict=lambda x: x.softmax(dim=1),
        classes=("cat", "dog"),
    )
    batch = Batch(
        inputs={},
        size=2,
        targets={"cls": torch.tensor([0, 1])},
        meta={"index": [10, 11], SOURCE_COLUMN: ["oxford", "clinic"]},
    )
    preds = {"cls": _CapturedTask(values=np.array([[0.9, 0.1], [0.2, 0.8]]), finite=np.array([True, True]))}
    images = [np.zeros((8, 8, 3), dtype=np.uint8), np.zeros((8, 8, 3), dtype=np.uint8)]
    ds_with = _build_dataset(
        name="t",
        images=images,
        image_locations=[None, None],
        batch=batch,
        predictions=preds,
        tasks=[task],
        source_meta_key=SOURCE_COLUMN,
    )
    assert [s.metadata["source"] for s in ds_with.samples] == ["oxford", "clinic"]

    ds_without = _build_dataset(
        name="t",
        images=images,
        image_locations=[None, None],
        batch=batch,
        predictions=preds,
        tasks=[task],
    )
    assert all("source" not in s.metadata for s in ds_without.samples)
