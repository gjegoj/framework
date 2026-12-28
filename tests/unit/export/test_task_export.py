"""Unit tests for Task-owned export resolution across all task families and custom tasks."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor, nn

from mlfw.core import Batch, ConfigError, Geometry, Layout, ModelOutput, Stage, TargetInfo, TensorInfo
from mlfw.export import DeployableModel, OnnxExporter, Pt2Exporter, TorchScriptExporter, export_model
from mlfw.models import CosineHead, LinearHead, Model
from mlfw.pipeline.export import resolve_task_export
from mlfw.tasks import (
    BinaryClassificationTask,
    BinarySegmentationTask,
    BinnedRegressionTask,
    ClassificationTask,
    ContrastiveTask,
    MetricLearningTask,
    MultilabelTask,
    RankingTask,
    RegressionTask,
    SegmentationTask,
    Task,
    TaskResult,
)


class _VectorModel(Model):
    def __init__(self, features: int = 4) -> None:
        super().__init__()
        self._features = features
        self.proj = nn.Linear(features, features)

    @property
    def feature_info(self) -> Mapping[str, TensorInfo | None]:
        return {"pooled": TensorInfo(Layout.GLOBAL, self._features)}

    def extract_features(self, inputs: Mapping[str, Any]) -> dict[str, Tensor]:
        return {"pooled": self.proj(inputs["x"])}


def test_classification_and_segmentation_export_modes() -> None:
    cls_task = ClassificationTask(TargetInfo("breed", classes=("a", "b", "c")))
    logits = torch.randn(2, 3)
    mode, post, meta = resolve_task_export(cls_task)
    assert mode == "softmax"
    assert meta == {"semantics": "multiclass", "classes": ["a", "b", "c"]}
    assert isinstance(post, nn.Module)
    torch.testing.assert_close(post(logits), cls_task.predict(logits))
    assert resolve_task_export(cls_task, "raw")[1] is None
    with pytest.raises(ConfigError, match="supports"):
        resolve_task_export(cls_task, "sigmoid")

    bin_task = BinaryClassificationTask(TargetInfo("species", classes=("cat", "dog")))
    bin_logits = torch.randn(2, 1)
    bin_mode, bin_post, bin_meta = resolve_task_export(bin_task)
    assert bin_mode == "sigmoid"
    assert bin_meta == {"semantics": "binary", "classes": ["cat", "dog"]}
    assert isinstance(bin_post, nn.Module)
    torch.testing.assert_close(bin_post(bin_logits), bin_task.predict(bin_logits))
    assert resolve_task_export(bin_task, "raw")[1] is None
    with pytest.raises(ConfigError, match="supports"):
        resolve_task_export(bin_task, "softmax")

    ml_task = MultilabelTask(TargetInfo("tags", classes=("x", "y"), num_outputs=2))
    ml_mode, _, ml_meta = resolve_task_export(ml_task)
    assert ml_mode == "sigmoid"
    assert ml_meta == {"semantics": "multilabel", "classes": ["x", "y"]}
    assert resolve_task_export(ml_task, "raw")[1] is None

    seg_task = SegmentationTask(TargetInfo("mask", classes=("bg", "fg", "edge"), geometry=Geometry.MASK))
    seg_logits = torch.randn(2, 3, 4, 4)
    seg_mode, seg_post, seg_meta = resolve_task_export(seg_task)
    assert seg_mode == "softmax"
    assert seg_meta == {"semantics": "multiclass", "classes": ["bg", "fg", "edge"]}
    assert isinstance(seg_post, nn.Module)
    torch.testing.assert_close(seg_post(seg_logits), seg_task.predict(seg_logits))

    bin_seg = BinarySegmentationTask(TargetInfo("mask", classes=("bg", "fg"), geometry=Geometry.MASK))
    bin_seg_mode, _, bin_seg_meta = resolve_task_export(bin_seg)
    assert bin_seg_mode == "sigmoid"
    assert bin_seg_meta == {"semantics": "binary", "classes": ["bg", "fg"]}
    assert resolve_task_export(bin_seg, "raw")[1] is None


def test_regression_and_binned_regression_export_modes() -> None:
    reg_task = RegressionTask(TargetInfo("score", num_outputs=2))
    reg_mode, reg_post, reg_meta = resolve_task_export(reg_task)
    assert reg_mode == "raw"
    assert reg_post is None
    assert reg_meta == {"semantics": "regression"}
    with pytest.raises(ConfigError, match="supports"):
        resolve_task_export(reg_task, "softmax")

    binned_1d = BinnedRegressionTask(TargetInfo("age", num_outputs=1, value_range=(0.0, 10.0)), num_bins=5)
    logits_1d = torch.randn(2, 5)
    exp_mode, exp_post, exp_meta = resolve_task_export(binned_1d)
    assert exp_mode == "expected"
    assert exp_meta == {"semantics": "regression"}
    assert isinstance(exp_post, nn.Module)
    torch.testing.assert_close(exp_post(logits_1d), binned_1d.predict(logits_1d))

    sm_mode, sm_post, sm_meta = resolve_task_export(binned_1d, "softmax")
    assert sm_mode == "softmax"
    assert sm_meta == {"semantics": "binned_regression", "bin_centers": [0.0, 2.5, 5.0, 7.5, 10.0]}
    assert isinstance(sm_post, nn.Module)
    probs_1d = sm_post(logits_1d)
    assert probs_1d.shape == (2, 5)
    torch.testing.assert_close(probs_1d.sum(dim=-1), torch.ones(2))
    assert resolve_task_export(binned_1d, "raw")[2] == {
        "semantics": "binned_regression",
        "bin_centers": [0.0, 2.5, 5.0, 7.5, 10.0],
    }

    binned_2d = BinnedRegressionTask(TargetInfo("coords", num_outputs=2, value_range=(0.0, 1.0)), num_bins=4)
    logits_2d = torch.randn(2, 8)
    _, sm_2d_post, sm_2d_meta = resolve_task_export(binned_2d, "softmax")
    assert isinstance(sm_2d_post, nn.Module)
    probs_2d = sm_2d_post(logits_2d)
    assert probs_2d.shape == (2, 2, 4)
    torch.testing.assert_close(probs_2d.sum(dim=-1), torch.ones(2, 2))
    assert "num_outputs" not in sm_2d_meta
    raw_2d_meta = resolve_task_export(binned_2d, "raw")[2]
    assert raw_2d_meta["num_outputs"] == 2


def test_metric_learning_contrastive_and_custom_task_export_modes() -> None:
    metric_task = MetricLearningTask(TargetInfo("id", classes=("a", "b", "c"), open_set=True), embedding_dim=8)
    raw = torch.randn(2, 8)
    ml_mode, ml_post, ml_meta = resolve_task_export(metric_task)
    assert ml_mode == "normalize"
    assert ml_meta == {"semantics": "embedding"}
    assert isinstance(ml_post, nn.Module)
    torch.testing.assert_close(ml_post(raw), metric_task.predict(raw))
    assert resolve_task_export(metric_task, "raw")[1] is None

    contrastive = ContrastiveTask(TargetInfo("pair", has_target=False), embedding_dim=8)
    c_mode, c_post, c_meta = resolve_task_export(contrastive)
    assert c_mode == "raw"
    assert c_post is None
    assert c_meta == {"semantics": "embedding"}
    norm_mode, norm_post, _ = resolve_task_export(contrastive, "normalize")
    assert norm_mode == "normalize"
    assert isinstance(norm_post, nn.Module)
    torch.testing.assert_close(norm_post(raw).norm(dim=1), torch.ones(2))

    class _CustomTask(Task):
        @property
        def output_info(self) -> TensorInfo:
            return TensorInfo(Layout.GLOBAL, 2)

        def compute_loss(self, model_output: ModelOutput, batch: Batch, stage: Stage) -> TaskResult:
            del batch, stage
            return TaskResult(loss=model_output.outputs[self.name].sum())

        def predict(self, output: Tensor) -> Tensor:
            return output.tanh()

    custom = _CustomTask(TargetInfo("custom", classes=("neg", "pos")))
    custom_mode, custom_post, custom_meta = resolve_task_export(custom)
    assert custom_mode == "predict"
    assert custom_meta == {"classes": ["neg", "pos"]}
    assert isinstance(custom_post, nn.Module)
    torch.testing.assert_close(custom_post(raw[:, :2]), raw[:, :2].tanh())
    assert resolve_task_export(custom, "raw")[1] is None


def test_normalize_is_per_embedding_for_grouped_outputs() -> None:
    contrastive = ContrastiveTask(TargetInfo("triplet", has_target=False), embedding_dim=2)
    _, post, _ = resolve_task_export(contrastive, "normalize")
    assert isinstance(post, nn.Module)
    grouped = torch.tensor([[[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]]])  # [B=1, N=3, D=2]
    normalized = post(grouped)
    torch.testing.assert_close(normalized.norm(dim=-1), torch.ones(1, 3))
    torch.testing.assert_close(normalized[0, 0], torch.tensor([0.4472, 0.8944]), atol=1e-4, rtol=0.0)

    # Changing only the negative must not move the anchor.
    changed = grouped.clone()
    changed[0, 2] = torch.tensor([36.0, -5.0])
    torch.testing.assert_close(post(changed)[0, 0], normalized[0, 0])


def test_builtin_subclass_with_custom_predict_separates_predict_and_parent_mode() -> None:
    class _TempScaledCls(ClassificationTask):
        def predict(self, output: Tensor) -> Tensor:
            return (output / 5.0).softmax(dim=1, dtype=torch.float32)

    cls_sub = _TempScaledCls(TargetInfo("breed", classes=("a", "b", "c")))
    logits = torch.tensor([[2.0, 0.0, -1.0], [0.0, 3.0, 1.0]])

    default_mode, default_post, _ = resolve_task_export(cls_sub)
    assert default_mode == "predict"
    assert isinstance(default_post, nn.Module)
    torch.testing.assert_close(default_post(logits), (logits / 5.0).softmax(dim=1))

    sm_mode, sm_post, _ = resolve_task_export(cls_sub, "softmax")
    assert sm_mode == "softmax"
    assert isinstance(sm_post, nn.Module)
    torch.testing.assert_close(sm_post(logits), logits.softmax(dim=1))
    assert not torch.allclose(sm_post(logits), default_post(logits))

    assert resolve_task_export(cls_sub, "raw")[1] is None

    class _LogPriceTask(RegressionTask):
        def predict(self, output: Tensor) -> Tensor:
            return output.expm1()

    task = _LogPriceTask(TargetInfo("price", num_outputs=1))
    raw = torch.full((2, 1), 2.0)
    reg_mode, reg_post, _ = resolve_task_export(task)
    assert reg_mode == "predict"
    assert isinstance(reg_post, nn.Module)
    torch.testing.assert_close(reg_post(raw), raw.expm1())
    assert resolve_task_export(task, "raw")[1] is None

    class _RenamedClassification(ClassificationTask):
        pass

    inherited = _RenamedClassification(TargetInfo("breed", classes=("a", "b")))
    assert resolve_task_export(inherited)[0] == "softmax"
    assert resolve_task_export(inherited, "raw")[1] is None


def test_cosine_head_defaults_classification_export_to_raw_and_marks_cosines() -> None:
    cls_task = ClassificationTask(TargetInfo("breed", classes=("a", "b", "c")))
    cosine_head = CosineHead(in_features=4, out_features=3)

    mode, post, meta = resolve_task_export(cls_task, head=cosine_head)
    assert mode == "raw"
    assert post is None
    assert meta == {"semantics": "multiclass", "classes": ["a", "b", "c"], "cosines": True}

    explicit_mode, explicit_post, explicit_meta = resolve_task_export(cls_task, "softmax", head=cosine_head)
    assert explicit_mode == "softmax"
    assert isinstance(explicit_post, nn.Module)
    assert "cosines" not in explicit_meta


def test_custom_task_predict_manages_buffer_and_eval_mode_across_backends(tmp_path: Path) -> None:
    class _BufferedEvalTask(Task):
        scale: Tensor

        def __init__(self, target_info: TargetInfo) -> None:
            super().__init__(target_info)
            self.register_buffer("scale", torch.tensor([1.0, 2.0, 3.0]), persistent=False)

        @property
        def output_info(self) -> TensorInfo:
            return TensorInfo(Layout.GLOBAL, 3)

        def compute_loss(self, model_output: ModelOutput, batch: Batch, stage: Stage) -> TaskResult:
            del batch, stage
            return TaskResult(loss=model_output.outputs[self.name].sum())

        def predict(self, output: Tensor) -> Tensor:
            factor = 10.0 if self.training else 1.0
            return output * self.scale * factor

    class _ParametricLoss(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(3, 3)

        def forward(self, inputs: Tensor, target: Tensor) -> Tensor:
            del target
            total: Tensor = self.proj(inputs).sum()
            return total

    model = _VectorModel(4)
    model.add_head("custom", "embedding", LinearHead(4, 3))
    task = _BufferedEvalTask(TargetInfo("custom"))
    task.set_loss(_ParametricLoss())
    task.train()
    model.train()

    mode, post, meta = resolve_task_export(task)
    assert mode == "predict"
    assert isinstance(post, nn.Module)
    graph = DeployableModel(model, ["x"], {"custom": post})
    example = (torch.randn(2, 4),)

    manifest = export_model(
        graph,
        example,
        {
            "pt2": Pt2Exporter(),
            "onnx": OnnxExporter(opset=18),
            "ts": TorchScriptExporter(),
        },
        tmp_path / "model",
        output_modes={"custom": mode},
        output_metadata={"custom": meta},
    )
    assert task.training is True
    assert task.loss is not None
    assert model.training is True
    assert len(manifest.artifacts) == 3

    # Training-only task.loss weights must not leak into .pt2 or .pt deployment archives.
    pt2_keys = set(torch.export.load(tmp_path / "model.pt2").state_dict.keys())
    ts_keys = set(torch.jit.load(str(tmp_path / "model.pt")).state_dict().keys())
    assert not any("loss" in key for key in pt2_keys), pt2_keys
    assert not any("loss" in key for key in ts_keys), ts_keys

    # Exported artifacts must reflect eval-mode behavior (factor=1.0), not train-mode (factor=10.0).
    model.eval()
    task.eval()
    with torch.no_grad():
        expected = task.predict(model({"x": example[0]}).outputs["custom"])
    for key, exporter in (("pt2", Pt2Exporter()), ("onnx", OnnxExporter()), ("ts", TorchScriptExporter())):
        (actual,) = exporter.load(tmp_path / f"model.{exporter.suffix}")(example)
        torch.testing.assert_close(actual, expected, msg=f"backend={key}")


def test_ranking_scores_export_without_preference_classes() -> None:
    ranking = RankingTask(TargetInfo("rank", classes=("right_wins", "left_wins")))
    mode, post, meta = resolve_task_export(ranking)
    assert mode == "raw"
    assert post is None
    assert meta == {"semantics": "score"}


def test_task_rejects_invalid_export_modes_declaration() -> None:
    for bad_modes in ("raw", (), ("raw", "raw"), ("  ",)):
        with pytest.raises(ConfigError, match="export_modes"):

            class _InvalidModesTask(Task):
                export_modes = bad_modes  # type: ignore[assignment]

                @property
                def output_info(self) -> TensorInfo:
                    return TensorInfo(Layout.GLOBAL, 1)

                def compute_loss(self, model_output: ModelOutput, batch: Batch, stage: Stage) -> TaskResult:
                    del model_output, batch, stage
                    raise AssertionError

                def predict(self, output: Tensor) -> Tensor:
                    return output


def test_resolve_export_returns_task_export_and_is_called_once() -> None:
    from unittest.mock import patch

    from mlfw.tasks import TaskExport

    binned = BinnedRegressionTask(TargetInfo("age", num_outputs=2, value_range=(0.0, 2.0)), num_bins=3)
    expected = binned.resolve_export("expected")
    assert isinstance(expected, TaskExport)
    assert expected.mode == "expected"
    assert expected.metadata == {"semantics": "regression"}
    assert isinstance(expected.postprocess, nn.Module)

    raw = binned.resolve_export("raw")
    assert raw.postprocess is None
    assert raw.metadata["num_outputs"] == 2

    cls_task = ClassificationTask(TargetInfo("breed", classes=("a", "b")))
    with patch.object(cls_task, "resolve_export", wraps=cls_task.resolve_export) as spy:
        mode, post, meta = resolve_task_export(cls_task, "softmax")
    assert spy.call_count == 1
    assert mode == "softmax"
    assert isinstance(post, nn.Module)
    assert meta == {"semantics": "multiclass", "classes": ["a", "b"]}
