"""Unit tests for ContrastiveTask and reserved-loss rejection across ordinary tasks."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from torch import Tensor, nn

from mlfw.core import (
    Batch,
    ConfigError,
    DataError,
    Geometry,
    Layout,
    ModelError,
    ModelOutput,
    Stage,
    TargetInfo,
    TensorInfo,
)
from mlfw.losses import (
    CompositeLoss,
    ContrastiveLoss,
    InfoNCELoss,
    MarginRankingLoss,
    NTXentLoss,
    RankNetLoss,
    TripletMarginLoss,
)
from mlfw.tasks import (
    BinaryClassificationTask,
    BinnedRegressionTask,
    ClassificationTask,
    ContrastiveTask,
    MultilabelTask,
    RegressionTask,
    SegmentationTask,
    task_registry,
)


class _VectorEmbeddingLoss(ContrastiveLoss):
    def forward(self, *embeddings: Tensor) -> Tensor:
        first, second = embeddings
        return (first - second).mean(dim=1)


class PairMSE(ContrastiveLoss):
    def validate_layout(self, *, num_embeddings: int | None, embedding_dim: int, named: bool | None = None) -> None:
        if num_embeddings not in (None, 2):
            raise ConfigError("PairMSE requires two embeddings.")

    def forward(self, *embeddings: Tensor) -> Tensor:
        first, second = embeddings
        return (first - second).square().mean()


def _empty_target_batch(batch_size: int) -> Batch:
    return Batch(inputs={"image": torch.zeros(batch_size, 3, 4, 4)}, size=batch_size)


def test_task_name_comes_from_target_info_for_both_supervised_and_targetless_tasks() -> None:
    species = TargetInfo("species", classes=("cat", "dog"))
    task = ClassificationTask(species)
    assert task.name == "species"
    assert task.target_info is species
    invalid: Any = "species"
    with pytest.raises(ConfigError, match="TargetInfo"):
        ClassificationTask(invalid)
    assert ContrastiveTask(TargetInfo("appearance", has_target=False), 2).name == "appearance"


def test_contrastive_rejects_even_an_encoder_without_class_or_shape_metadata() -> None:
    with pytest.raises(ConfigError, match=r"appearance.*target_encoder"):
        ContrastiveTask(TargetInfo("appearance"), embedding_dim=2)


def test_contrastive_task_is_registered_and_reports_global_output_info() -> None:
    assert task_registry.get("contrastive") is ContrastiveTask
    task = ContrastiveTask(TargetInfo("appearance", has_target=False), embedding_dim=128)
    task.set_loss(NTXentLoss(temperature=0.1))

    assert task.output_info == TensorInfo(Layout.GLOBAL, 128)
    assert task.metric_inputs(ModelOutput(outputs={}), _empty_target_batch(2), Stage.VAL) is None
    with pytest.raises(ConfigError, match="no named metric views"):
        task.metric_inputs(ModelOutput(outputs={}), _empty_target_batch(2), Stage.VAL, view="bins")


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"group_size": 1, "named": True}, "group_size"),
        ({"group_size": 2.5, "named": False}, "group_size"),
        ({"group_size": None, "named": False}, "group_size"),
        ({"group_size": 2, "named": "yes"}, "named"),
        ({"group_size": True, "named": False}, "group_size"),
    ],
)
def test_contrastive_rejects_bad_group_before_loss_binding(options: dict[str, Any], match: str) -> None:
    task = ContrastiveTask(TargetInfo("trip", has_target=False), embedding_dim=2)
    task.resolve_inputs(group_size=3, named=True)
    with pytest.raises(ConfigError, match=match):
        task.resolve_inputs(**options)
    task.set_loss(TripletMarginLoss())


def test_contrastive_task_predict_preserves_raw_embeddings_for_both_layouts() -> None:
    raw = torch.arange(12, dtype=torch.float16).reshape(3, 4) - 5.0
    two_view = ContrastiveTask(TargetInfo("views", has_target=False), embedding_dim=4)
    two_view.set_loss(NTXentLoss(temperature=0.1))
    triplet = ContrastiveTask(TargetInfo("trip", has_target=False), embedding_dim=4)
    triplet.set_loss(TripletMarginLoss(margin=1.0))

    for task in (two_view, triplet):
        predicted = task.predict(raw)
        assert predicted.dtype is raw.dtype
        torch.testing.assert_close(predicted, raw, rtol=0.0, atol=0.0)


def test_contrastive_task_two_view_matches_direct_loss_and_supports_switching() -> None:
    # Two rows, two views interleaved as (a0, b0, a1, b1).
    embeddings = torch.tensor(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
        ],
        requires_grad=True,
    )
    batch = _empty_target_batch(2)
    output = ModelOutput(outputs={"appearance": embeddings.view(2, 2, 2)})

    nt_task = ContrastiveTask(TargetInfo("appearance", has_target=False), embedding_dim=2)
    nt_task.set_loss(NTXentLoss(temperature=1.0))
    nt_routed = ContrastiveTask(TargetInfo("appearance", has_target=False), embedding_dim=2)
    nt_routed.resolve_inputs(group_size=2, named=False)
    nt_routed.set_loss(NTXentLoss(temperature=1.0))

    res_direct = nt_task.compute_loss(output, batch, Stage.TRAIN)
    res_routed = nt_routed.compute_loss(output, batch, Stage.TRAIN)
    torch.testing.assert_close(res_direct.loss, res_routed.loss, rtol=0.0, atol=0.0)
    torch.testing.assert_close(
        res_direct.loss,
        NTXentLoss(temperature=1.0)(torch.eye(2), torch.eye(2)),
        rtol=1e-6,
        atol=1e-6,
    )

    # Switch cleanly to InfoNCELoss on the same task instance.
    nt_task.set_loss(InfoNCELoss(temperature=1.0))
    res_info = nt_task.compute_loss(output, batch, Stage.TRAIN)
    torch.testing.assert_close(
        res_info.loss,
        InfoNCELoss(temperature=1.0)(torch.eye(2), torch.eye(2)),
        rtol=1e-6,
        atol=1e-6,
    )
    res_info.loss.backward()
    assert embeddings.grad is not None and embeddings.grad.abs().sum().item() > 0.0


def test_contrastive_task_triplet_matches_exact_values_distance_parity_and_gradients() -> None:
    # Row 0: anchor=(0,0), positive=(2,0), negative=(1,0) -> max(0, 2 - 1 + 1) = 2.0
    # Row 1: anchor=(0,0), positive=(2,0), negative=(4,0) -> max(0, 2 - 4 + 1) = 0.0
    # Mean = 1.0
    flat = torch.tensor(
        [
            [0.0, 0.0],
            [2.0, 0.0],
            [1.0, 0.0],
            [0.0, 0.0],
            [2.0, 0.0],
            [4.0, 0.0],
        ],
        dtype=torch.float16,
    )
    batch = _empty_target_batch(2)
    output = ModelOutput(outputs={"similarity": flat.view(2, 3, 2)})

    task = ContrastiveTask(TargetInfo("similarity", has_target=False), embedding_dim=2)
    task.set_loss(TripletMarginLoss(margin=1.0))
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        result = task.compute_loss(output, batch, Stage.TRAIN)

    assert result.loss.ndim == 0 and result.loss.dtype is torch.float32
    assert result.loss.item() == pytest.approx(1.0, rel=1e-5)

    # An explicit Euclidean distance with eps=0 gives the same mean.
    task.set_loss(TripletMarginLoss(distance_function=nn.PairwiseDistance(p=2, eps=0.0), margin=1.0))
    parity_result = task.compute_loss(output, batch, Stage.VAL)
    assert parity_result.loss.item() == pytest.approx(1.0, rel=1e-5)

    # Non-collinear active triplet sends finite nonzero gradients to anchor, positive, and negative.
    nondegenerate = torch.tensor(
        [[0.0, 0.0], [2.0, 0.0], [0.0, 1.0]],
        dtype=torch.float16,
        requires_grad=True,
    )
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        grad_result = task.compute_loss(
            ModelOutput(outputs={"similarity": nondegenerate.unsqueeze(0)}),
            _empty_target_batch(1),
            Stage.TRAIN,
        )
    assert grad_result.loss.dtype is torch.float32
    grad_result.loss.backward()
    assert nondegenerate.grad is not None and torch.isfinite(nondegenerate.grad).all()
    for role_idx in range(3):
        assert nondegenerate.grad[role_idx].abs().sum().item() > 0.0


def test_contrastive_task_triplet_allows_single_row_and_1d_embeddings() -> None:
    task = ContrastiveTask(TargetInfo("similarity", has_target=False), embedding_dim=1)
    task.set_loss(TripletMarginLoss(margin=1.0))
    flat = torch.tensor([[0.0], [2.0], [1.0]])
    result = task.compute_loss(
        ModelOutput(outputs={"similarity": flat.view(-1, 3, task.embedding_dim)}), _empty_target_batch(1), Stage.VAL
    )
    assert result.loss.ndim == 0
    assert result.loss.item() == pytest.approx(2.0, rel=1e-6)


def test_contrastive_task_deferred_loss_and_failed_replacement_semantics() -> None:
    task = ContrastiveTask(TargetInfo("appearance", has_target=False), embedding_dim=4)
    with pytest.raises(ConfigError, match=r"appearance.*explicit loss"):
        task.set_loss()
    with pytest.raises(ConfigError, match=r"appearance.*set_loss"):
        task.compute_loss(ModelOutput(outputs={"appearance": torch.randn(4, 4)}), _empty_target_batch(2), Stage.TRAIN)

    original = NTXentLoss(temperature=0.1)
    task.set_loss(original)

    with pytest.raises(ConfigError, match="CompositeLoss"):
        task.set_loss(CompositeLoss({"pair": InfoNCELoss(0.1)}))
    assert task.loss is original


def test_before_routing_loss_does_not_fix_group_size_and_actual_count_is_checked() -> None:
    task = ContrastiveTask(TargetInfo("pair", has_target=False), embedding_dim=2)
    task.set_loss(PairMSE())
    task.set_loss(TripletMarginLoss())
    pair = ModelOutput(outputs={"pair": torch.ones(2, 2, 2)})
    with pytest.raises(ModelError, match="three"):
        task.compute_loss(pair, _empty_target_batch(2), Stage.TRAIN)
    task.set_loss(InfoNCELoss(1.0))
    with pytest.raises(ModelError, match="two"):
        task.compute_loss(ModelOutput(outputs={"pair": torch.ones(2, 3, 2)}), _empty_target_batch(2), Stage.TRAIN)


def test_project_loss_allows_one_scalar_pair_with_exact_gradients() -> None:
    task = ContrastiveTask(TargetInfo("pair", has_target=False), embedding_dim=1)
    task.set_loss(PairMSE())
    values = torch.tensor([[[2.0], [1.0]]], requires_grad=True)
    loss = task.compute_loss(ModelOutput(outputs={"pair": values}), _empty_target_batch(1), Stage.TRAIN).loss
    assert loss.item() == 1.0
    loss.backward()
    torch.testing.assert_close(values.grad, torch.tensor([[[2.0], [-2.0]]]))


def test_custom_distance_remains_trainable_under_original_module_path() -> None:
    class Distance(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scale = nn.Parameter(torch.tensor(1.0))

        def forward(self, x: Tensor, y: Tensor) -> Tensor:
            return torch.mul(self.scale, torch.linalg.vector_norm(x - y, dim=1))

    distance = Distance()
    loss = TripletMarginLoss(distance_function=distance)
    task = ContrastiveTask(TargetInfo("trip", has_target=False), 1)
    task.set_loss(loss)
    assert task.loss is loss
    assert list(task.state_dict()) == ["loss.distance_function.scale"]
    native = nn.TripletMarginWithDistanceLoss(distance_function=Distance())
    loss.load_state_dict(native.state_dict(), strict=True)
    native.load_state_dict(loss.state_dict(), strict=True)
    task.compute_loss(
        ModelOutput(outputs={"trip": torch.tensor([[[0.0], [2.0], [1.0]]])}), _empty_target_batch(1), Stage.TRAIN
    ).loss.backward()
    torch.testing.assert_close(distance.scale.grad, torch.tensor(1.0))


def test_contrastive_task_supports_custom_embedding_loss_and_enforces_scalar_output() -> None:
    task = ContrastiveTask(TargetInfo("custom", has_target=False), embedding_dim=3)
    task.set_loss(PairMSE())
    result = task.compute_loss(
        ModelOutput(outputs={"custom": torch.randn(2, 2, 3)}), _empty_target_batch(2), Stage.TRAIN
    )
    assert result.loss.ndim == 0

    task.set_loss(_VectorEmbeddingLoss())
    with pytest.raises(ModelError, match="scalar"):
        task.compute_loss(ModelOutput(outputs={"custom": torch.randn(2, 2, 3)}), _empty_target_batch(2), Stage.TRAIN)


@pytest.mark.parametrize("embedding_dim", [0, -1, True])
def test_contrastive_task_rejects_invalid_embedding_dim(embedding_dim: int) -> None:
    with pytest.raises(ConfigError, match="embedding_dim"):
        ContrastiveTask(TargetInfo("bad", has_target=False), embedding_dim=embedding_dim)


def test_contrastive_task_allows_zero_weight() -> None:
    assert ContrastiveTask(TargetInfo("aux", has_target=False), embedding_dim=2, weight=0.0).weight == 0.0


@pytest.mark.parametrize("weight", [-1.0, float("inf"), float("nan"), True])
def test_contrastive_task_rejects_invalid_weight(weight: float) -> None:
    with pytest.raises(ConfigError, match="weight"):
        ContrastiveTask(TargetInfo("bad", has_target=False), embedding_dim=4, weight=weight)


def test_in_batch_objectives_reject_scalar_embeddings_even_when_installed_later() -> None:
    task = ContrastiveTask(TargetInfo("similarity", has_target=False), embedding_dim=1)
    with pytest.raises(ConfigError, match="embedding_dim"):
        task.set_loss(NTXentLoss(temperature=0.1))
    original = TripletMarginLoss()
    task.set_loss(original)
    with pytest.raises(ConfigError, match="embedding_dim"):
        task.set_loss(InfoNCELoss(temperature=0.1))
    assert task.loss is original


def test_custom_triplet_receives_ordered_fp32_embeddings_under_autocast() -> None:
    class TripletDifference(ContrastiveLoss):
        def forward(self, *embeddings: Tensor) -> Tensor:
            anchor, positive, negative = embeddings
            return (anchor + 2 * positive - negative).mean()

    task = ContrastiveTask(TargetInfo("trip", has_target=False), embedding_dim=1)
    task.set_loss(TripletDifference())
    vectors = torch.tensor([[1.0], [60000.0], [3.0]], dtype=torch.float16, requires_grad=True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        result = task.compute_loss(
            ModelOutput(outputs={"trip": vectors.unsqueeze(0)}), _empty_target_batch(1), Stage.TRAIN
        )
    assert result.loss.dtype == torch.float32
    assert result.loss.item() == 119998.0
    result.loss.backward()
    torch.testing.assert_close(vectors.grad, vectors.new_tensor([[1.0], [2.0], [-1.0]]))


def test_custom_embedding_loss_must_use_mean_reduction() -> None:
    class SumLoss(PairMSE):
        reduction = "sum"

    with pytest.raises(ConfigError, match="reduction='mean'"):
        ContrastiveTask(TargetInfo("bad", has_target=False), embedding_dim=4).set_loss(SumLoss())


@pytest.mark.parametrize(
    ("bad_loss", "match"),
    [
        (RankNetLoss(), "does not accept"),
        (nn.MSELoss(), "does not accept"),
        (CompositeLoss({"a": NTXentLoss(temperature=0.1)}), "CompositeLoss"),
        (nn.TripletMarginLoss(), "triplet_margin"),
        (nn.TripletMarginWithDistanceLoss(), "triplet_margin"),
    ],
)
def test_contrastive_task_rejects_incompatible_or_invalid_losses(bad_loss: nn.Module, match: str) -> None:
    with pytest.raises(ConfigError, match=match):
        ContrastiveTask(TargetInfo("bad", has_target=False), embedding_dim=4).set_loss(bad_loss)


def test_contrastive_rejects_only_its_own_target() -> None:
    task = ContrastiveTask(TargetInfo("pair", has_target=False), embedding_dim=1)
    task.set_loss(PairMSE())
    output = ModelOutput({"pair": torch.tensor([[[1.0], [3.0]]])})
    batch = Batch({}, size=1, targets={"extra": torch.tensor([0])})
    assert task.compute_loss(output, batch, Stage.TRAIN).loss.item() == 4.0
    batch.targets["pair"] = torch.tensor([1])
    with pytest.raises(DataError, match=r"pair.*unexpected"):
        task.compute_loss(output, batch, Stage.TRAIN)


def test_contrastive_task_rejects_invalid_head_output_shapes_with_model_error() -> None:
    task = ContrastiveTask(TargetInfo("appearance", has_target=False), embedding_dim=4)
    task.set_loss(NTXentLoss(temperature=0.1))
    batch = _empty_target_batch(2)

    with pytest.raises(ModelError, match="missing model output"):
        task.compute_loss(ModelOutput(outputs={}), batch, Stage.TRAIN)
    with pytest.raises(ModelError, match="shape"):
        task.compute_loss(ModelOutput(outputs={"appearance": torch.randn(2, 4)}), batch, Stage.TRAIN)
    with pytest.raises(ModelError, match="floating-point"):
        task.compute_loss(ModelOutput(outputs={"appearance": torch.ones(4, 4, dtype=torch.int64)}), batch, Stage.TRAIN)


@pytest.mark.parametrize(
    "reserved_loss",
    [
        PairMSE(),
        NTXentLoss(temperature=0.1),
        InfoNCELoss(temperature=0.1),
        TripletMarginLoss(),
        MarginRankingLoss(),
        nn.TripletMarginLoss(margin=1.0),
        nn.TripletMarginWithDistanceLoss(margin=1.0),
        nn.MarginRankingLoss(margin=1.0),
        RankNetLoss(),
    ],
)
def test_ordinary_tasks_reject_grouped_losses_on_first_install_and_replacement(
    reserved_loss: nn.Module,
) -> None:
    cls_info = TargetInfo(name="cls", classes=("a", "b", "c"))
    bin_info = TargetInfo(name="bin", classes=("neg", "pos"))
    ml_info = TargetInfo(name="tags", classes=("a", "b"), num_outputs=2)
    seg_info = TargetInfo(name="mask", classes=("bg", "fg"), geometry=Geometry.MASK)
    reg_info = TargetInfo(name="age", num_outputs=1, value_range=(0.0, 100.0))

    for task in (
        ClassificationTask(cls_info),
        BinaryClassificationTask(bin_info),
        MultilabelTask(ml_info),
        SegmentationTask(seg_info),
        RegressionTask(reg_info),
        BinnedRegressionTask(reg_info, num_bins=5),
    ):
        with pytest.raises(ConfigError):
            task.set_loss(reserved_loss)
        assert task.loss is None

        task.set_loss()
        previous = task.loss
        with pytest.raises(ConfigError):
            task.set_loss(reserved_loss)
        assert task.loss is previous


def test_multilabel_task_rejects_nested_info_nce_and_reports_term_path() -> None:
    ml_info = TargetInfo(name="tags", classes=("a", "b", "c"), num_outputs=3)
    composite = CompositeLoss({"bce": nn.BCEWithLogitsLoss(), "aux": InfoNCELoss(temperature=0.1)})

    with pytest.raises(ConfigError, match=r"loss\.losses\.aux"):
        MultilabelTask(ml_info).set_loss(composite)


def test_project_loss_returning_python_number_reports_task_and_type() -> None:
    class DetachedLoss(ContrastiveLoss):
        def forward(self, *embeddings: Tensor) -> Any:
            return embeddings[0].mean().item()

    task = ContrastiveTask(TargetInfo("appearance", has_target=False), embedding_dim=2)
    task.set_loss(DetachedLoss())
    with pytest.raises(ModelError, match=r"appearance.*DetachedLoss.*scalar.*float"):
        task.compute_loss(ModelOutput(outputs={"appearance": torch.ones(2, 2, 2)}), _empty_target_batch(2), Stage.TRAIN)
