"""Unit tests for EmbeddingMetric, RecallAtK, MeanAveragePrecision, and Verification."""

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn
from torchmetrics.retrieval import RetrievalHitRate, RetrievalMAP

from mlfw.config import ComponentConfig, instantiate
from mlfw.core import Batch, ConfigError, DataError, Layout, ModelOutput, Stage, TargetInfo, TensorInfo
from mlfw.metrics import MeanAveragePrecision, RecallAtK, Verification, metric_registry, retrieval
from mlfw.tasks import Task, TaskResult
from mlfw.training import TrainingModule


def _pairwise_retrieval_inputs(
    embeddings: torch.Tensor, labels: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    normalized = F.normalize(embeddings, dim=1)
    sim = normalized @ normalized.T
    n = len(labels)
    off_diag = ~torch.eye(n, dtype=torch.bool)
    preds = sim[off_diag]
    targets = (labels.unsqueeze(1) == labels.unsqueeze(0))[off_diag]
    indexes = torch.arange(n).unsqueeze(1).expand(n, n)[off_diag]
    return preds, targets, indexes


def test_recall_at_k_and_map_match_torchmetrics_retrieval_references_across_block_sizes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(42)
    embeddings = torch.randn(14, 16)
    labels = torch.tensor([0, 0, 0, 1, 1, 2, 2, 2, 3, 3, 4, 4, 5, 6])  # Includes singleton IDs 5 and 6.
    preds, targets, indexes = _pairwise_retrieval_inputs(embeddings, labels)

    for k in (1, 3, 5):
        ref_recall = RetrievalHitRate(top_k=k, empty_target_action="neg")
        ref_recall.update(preds, targets, indexes=indexes)
        for block_size in (3, 1024):
            monkeypatch.setattr(retrieval, "_BLOCK_SIZE", block_size)
            metric = RecallAtK(k=k)
            metric.update(embeddings[:6], labels[:6])
            metric.update(embeddings[6:], labels[6:])
            assert torch.isclose(metric.compute(), ref_recall.compute(), atol=1e-5)

    # TorchMetrics RetrievalMAP expects non-negative scores; map cosines [-1, 1] -> [0, 1] preserving rank order.
    ref_map = RetrievalMAP(empty_target_action="skip")
    ref_map.update((preds + 1.0) * 0.5, targets, indexes=indexes)
    for block_size in (3, 1024):
        monkeypatch.setattr(retrieval, "_BLOCK_SIZE", block_size)
        map_metric = MeanAveragePrecision()
        map_metric.update(embeddings[:5], labels[:5])
        map_metric.update(embeddings[5:], labels[5:])
        assert torch.isclose(map_metric.compute(), ref_map.compute(), atol=1e-5)


def test_verification_separates_perfect_collapsed_and_random_galleries_accurately(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Perfect orthogonal clusters -> best_balanced_accuracy == 1.0, threshold in (0, 1].
    monkeypatch.setattr(retrieval, "_BLOCK_SIZE", 2)
    perfect_emb = torch.tensor(
        [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
    )
    perfect_lbl = torch.tensor([0, 0, 1, 1, 2, 2])
    perfect_metric = Verification()
    perfect_metric.update(perfect_emb, perfect_lbl)
    perfect_res = perfect_metric.compute()
    assert perfect_res["best_balanced_accuracy"].item() == pytest.approx(1.0, abs=1e-6)
    assert 0.0 < perfect_res["threshold"].item() <= 1.0

    # 2. Collapsed encoder (all identical vectors) -> honest random baseline 0.50 (not inflated by class imbalance).
    collapsed_emb = torch.ones(10, 4)
    collapsed_lbl = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 4, 4])
    collapsed_metric = Verification()
    collapsed_metric.update(collapsed_emb, collapsed_lbl)
    collapsed_res = collapsed_metric.compute()
    assert collapsed_res["best_balanced_accuracy"].item() == pytest.approx(0.5, abs=1e-6)

    # 3. General gallery: reported best_balanced_accuracy matches exact pairwise evaluation at reported threshold.
    torch.manual_seed(7)
    monkeypatch.setattr(retrieval, "_BLOCK_SIZE", 5)
    emb = torch.randn(16, 8)
    lbl = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6])
    metric = Verification()
    metric.update(emb, lbl)
    res = metric.compute()

    preds, same, _ = _pairwise_retrieval_inputs(emb, lbl)
    threshold = res["threshold"].item()
    predicted_same = preds >= threshold
    tpr = predicted_same[same].float().mean()
    tnr = (~predicted_same[~same]).float().mean()
    assert torch.isclose(res["best_balanced_accuracy"], 0.5 * (tpr + tnr), atol=1e-5)


def test_embedding_metrics_registry_and_validation_refusals() -> None:
    assert isinstance(instantiate(ComponentConfig(target="recall_at_k", k=5), metric_registry), RecallAtK)
    assert isinstance(instantiate(ComponentConfig(target="map"), metric_registry), MeanAveragePrecision)
    assert isinstance(instantiate(ComponentConfig(target="verification"), metric_registry), Verification)

    with pytest.raises(ConfigError, match="'k'"):
        RecallAtK(k=0)
    with pytest.raises(ConfigError, match="num_thresholds"):
        Verification(num_thresholds=1)

    # NaN embedding refusal.
    nan_metric = RecallAtK(k=1)
    nan_metric.update(torch.tensor([[1.0, float("nan")], [0.0, 1.0]]), torch.tensor([0, 1]))
    with pytest.raises(DataError, match="NaN or Inf"):
        nan_metric.compute()

    # Single identity refusal.
    single_id = RecallAtK(k=1)
    single_id.update(torch.randn(4, 3), torch.zeros(4, dtype=torch.long))
    with pytest.raises(DataError, match="at least 2 distinct identities"):
        single_id.compute()

    # Too small gallery for Recall@K.
    small = RecallAtK(k=4)
    small.update(torch.randn(4, 3), torch.tensor([0, 0, 1, 1]))
    with pytest.raises(DataError, match="more than 4"):
        small.compute()

    # No repeating identity for mAP / Verification.
    no_pairs = MeanAveragePrecision()
    no_pairs.update(torch.randn(3, 4), torch.tensor([0, 1, 2]))
    with pytest.raises(DataError, match="appear twice"):
        no_pairs.compute()


def test_training_module_skips_unupdated_stage_metrics_and_logs_verification_dict() -> None:
    class _ValOnlyTask(Task):
        def __init__(self) -> None:
            super().__init__(TargetInfo("identity"), weight=1.0)
            self.set_loss(nn.Identity())

        @property
        def prediction_info(self) -> TensorInfo:
            return TensorInfo(Layout.GLOBAL, 4)

        def compute(self, model_output: ModelOutput, batch: Batch, stage: Stage) -> TaskResult:
            return TaskResult(loss=(model_output.outputs[self.name] * 0.0).sum())

        def metric_inputs(
            self,
            model_output: ModelOutput,
            batch: Batch,
            stage: Stage,
            *,
            view: str | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor] | None:
            if stage is Stage.TRAIN:
                return None
            return model_output.outputs[self.name], batch.targets[self.name]

        def predict(self, output: torch.Tensor) -> torch.Tensor:
            return F.normalize(output, dim=1)

    class _IdentityModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(4, 4)

        def forward(self, inputs: dict[str, torch.Tensor]) -> ModelOutput:
            return ModelOutput(outputs={"identity": self.linear(inputs["x"])})

    module = TrainingModule(
        model=_IdentityModel(),
        tasks={"identity": _ValOnlyTask()},
        metrics={"identity": {None: {"recall_at_1": RecallAtK(k=1), "verification": Verification()}}},
        optimizer_factory=lambda params: torch.optim.SGD(params, lr=0.1),
    )
    batch = Batch(inputs={"x": torch.randn(6, 4)}, size=6, targets={"identity": torch.tensor([0, 0, 1, 1, 2, 2])})

    with patch.object(module, "log") as log:
        module.training_step(batch, 0)
        module.on_train_epoch_end()  # Must skip compute() cleanly without raising on empty gallery.
        train_logged = {call.args[0] for call in log.call_args_list}
        assert "train/identity/recall_at_1" not in train_logged

        module.validation_step(batch, 0)
        module.on_validation_epoch_end()
        val_logged = {call.args[0] for call in log.call_args_list}
        assert {
            "val/identity/recall_at_1",
            "val/identity/best_balanced_accuracy",
            "val/identity/threshold",
        } <= val_logged
