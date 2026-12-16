"""Unit tests for EmbeddingMetric, RecallAtK, MeanAveragePrecision, and Verification."""

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn
from torchmetrics import MetricCollection
from torchmetrics.retrieval import RetrievalHitRate, RetrievalMAP

from mlfw.config import ComponentConfig, instantiate
from mlfw.core import Batch, ConfigError, DataError, ModelOutput, TargetInfo
from mlfw.metrics import MeanAveragePrecision, RecallAtK, Verification, metric_registry, retrieval
from mlfw.tasks import MetricLearningTask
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
    assert collapsed_res["threshold"].item() == -1.0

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


@pytest.mark.parametrize(("dtype", "autocast"), [(torch.float32, False), (torch.float32, True), (torch.float16, True)])
def test_verification_resolves_close_directions_in_fp32(dtype: torch.dtype, autocast: bool) -> None:
    metric = Verification()
    embeddings = torch.tensor([[1.0, t] for t in (0.0, 0.01, 0.06, 0.07)], dtype=dtype, requires_grad=True)
    metric.update(embeddings[:2], torch.tensor([2, 2]))
    metric.update(embeddings[2:], torch.tensor([3, 3]))
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        result = metric.compute()
    assert result["best_balanced_accuracy"].item() == 1.0
    assert result["threshold"].item() == pytest.approx(0.999)
    assert not metric.embeddings[0].requires_grad
    assert not metric.state_dict()
    metric.reset()
    assert not metric.embeddings and not metric.labels


def test_verification_includes_pairs_exactly_on_the_threshold() -> None:
    metric = Verification()
    embeddings = torch.tensor([[1, 1, 1, 1], [-1, 1, 1, 1], [0, 1, 0.02, -0.02]])
    metric.update(embeddings, torch.tensor([2, 2, 3]))
    result = metric.compute()
    assert result["best_balanced_accuracy"].item() == 1.0
    assert result["threshold"].item() == 0.5


def test_verification_chooses_lowest_threshold_when_rates_tie() -> None:
    metric = Verification(num_thresholds=5)
    embeddings = torch.tensor([[2, 1, -1], [2, -2, 1], [1, -2, -1], [1, -1, -1], [0, 0, -2]], dtype=torch.float32)
    metric.update(embeddings, torch.tensor([2, 2, 2, 3, 3]))
    result = metric.compute()
    # At 0 and 0.5 the rates are (4/4, 1/6) and (2/4, 4/6), respectively.
    assert result["best_balanced_accuracy"].item() == pytest.approx(7 / 12)
    assert result["threshold"].item() == 0.0


@pytest.mark.parametrize(
    ("embeddings", "labels", "message"),
    [
        (torch.ones(2, 3, dtype=torch.long), torch.tensor([0, 1]), "floating"),
        (torch.ones(2, 3), torch.tensor([0.1, 1.9]), "integer"),
        (torch.ones(2, 3), torch.tensor([False, True]), "integer"),
        (torch.ones(2, 0), torch.tensor([0, 1]), "embeddings"),
        (torch.ones(3, 2), torch.tensor([0, 1]), "embeddings"),
    ],
)
def test_gallery_rejects_invalid_batches(embeddings: torch.Tensor, labels: torch.Tensor, message: str) -> None:
    with pytest.raises(DataError, match=message):
        RecallAtK().update(embeddings, labels)


def test_gallery_rejects_changed_embedding_width_before_concatenation() -> None:
    metric = RecallAtK()
    metric.update(torch.ones(2, 3), torch.tensor([0, 1]))
    with pytest.raises(DataError, match=r"3.*4"):
        metric.update(torch.ones(2, 4), torch.tensor([0, 1]))


def test_gallery_rejects_zero_directions() -> None:
    metric = MeanAveragePrecision()
    metric.update(torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]), torch.tensor([0, 0, 1]))
    with pytest.raises(DataError, match="zero"):
        metric.compute()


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


@pytest.mark.parametrize("prebuilt", [False, True])
def test_training_skips_empty_stages_and_logs_each_gallery_metric_by_alias(prebuilt: bool) -> None:
    class IdentityModel(nn.Module):
        def forward(self, inputs: dict[str, torch.Tensor]) -> ModelOutput:
            return ModelOutput(outputs={"identity": inputs["x"]})

    task = MetricLearningTask(TargetInfo("identity", classes=("a", "b"), open_set=True), embedding_dim=2)
    task.set_loss()
    metrics = {"recall_at_1": RecallAtK(), "map": MeanAveragePrecision(), "verification": Verification(5)}
    x, y = [1.0, 0.0], [0.0, 1.0]
    if prebuilt:
        # A first update can make TorchMetrics share gallery lists across members.
        collection = MetricCollection({**metrics, "fine": Verification(9)})
        collection.update(torch.tensor([x, y]), torch.tensor([0, 1]))
    module = TrainingModule(
        model=IdentityModel(),
        tasks={"identity": task},
        metrics={"identity": {None: collection if prebuilt else metrics}},
        optimizer_factory=lambda params: torch.optim.SGD(params, lr=0.1),
    )
    with patch.object(module, "log") as log:
        module.training_step(Batch({"x": torch.tensor([x, y])}, 2, {"identity": torch.tensor([0, 1])}), 0)
        module.on_train_epoch_end()
        assert {call.args[0] for call in log.call_args_list} == {"train/identity/loss", "train/loss"}

        module.validation_step(Batch({"x": torch.tensor([x, y])}, 2, {"identity": torch.tensor([2, 3])}), 0)
        module.validation_step(
            Batch({"x": torch.tensor([x, y, [-1.0, 0.0]])}, 3, {"identity": torch.tensor([2, 3, 4])}), 1
        )
        log.reset_mock()
        module.on_validation_epoch_end()

    expected = {
        "val/identity/recall_at_1": 0.8,
        "val/identity/map": 1.0,
        "val/identity/verification/best_balanced_accuracy": 1.0,
        "val/identity/verification/threshold": 0.5,
    }
    if prebuilt:
        expected.update({"val/identity/fine/best_balanced_accuracy": 1.0, "val/identity/fine/threshold": 0.25})
    assert {call.args[0]: call.args[1].item() for call in log.call_args_list} == pytest.approx(expected)
