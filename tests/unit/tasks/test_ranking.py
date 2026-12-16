"""Unit tests for RankingTask pairwise score supervision and preference contracts."""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch
from torch import nn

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
from mlfw.losses import CompositeLoss, MarginRankingLoss, NTXentLoss, RankingLoss, RankNetLoss
from mlfw.tasks import RankingTask, task_registry


def _hard_target_info(name: str = "quality") -> TargetInfo:
    return TargetInfo(name=name, classes=("second", "first"))


def _prob_target_info(name: str = "quality") -> TargetInfo:
    return TargetInfo(name=name, num_outputs=1, value_range=(0.0, 1.0))


def _pair_batch(name: str, target: torch.Tensor) -> Batch:
    batch_size = target.shape[0]
    return Batch(
        inputs={
            "first": torch.zeros(batch_size, 3, 4, 4),
            "second": torch.zeros(batch_size, 3, 4, 4),
        },
        size=batch_size,
        targets={name: target},
    )


@pytest.mark.parametrize("num_scores", [1, True, 2.0, None])
def test_ranking_rejects_bad_group_before_loss_binding(num_scores: Any) -> None:
    task = RankingTask(_hard_target_info())
    task.resolve_inputs(group_size=2, named=True)
    with pytest.raises(ConfigError, match="group_size"):
        task.resolve_inputs(group_size=num_scores, named=True)
    task.set_loss(RankNetLoss())


def test_ranking_task_is_registered_and_preserves_prediction_shapes() -> None:
    assert task_registry.get("ranking") is RankingTask
    task = RankingTask(_hard_target_info())
    task.set_loss(RankNetLoss())

    assert task.output_info == TensorInfo(Layout.GLOBAL, 1)
    probability_task = RankingTask(_prob_target_info())
    probability_task.set_loss(RankNetLoss())
    assert probability_task.output_info == TensorInfo(Layout.GLOBAL, 1)
    assert task.loss_kwargs() == {}

    two_scores = torch.tensor([[2.0], [-1.0]])
    one_score = torch.tensor([[2.0]])
    pred_two = task.predict(two_scores)
    pred_one = task.predict(one_score)
    assert pred_two.shape == (2, 1)
    assert pred_one.shape == (1, 1)
    torch.testing.assert_close(pred_two, two_scores, rtol=0.0, atol=0.0)
    torch.testing.assert_close(pred_one, one_score, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("classes", [("right", "left"), ("0", "1"), ("first", "second"), ("-1", "1")])
def test_hard_preferences_use_class_indices_with_custom_label_names(classes: tuple[str, str]) -> None:
    task = RankingTask(TargetInfo(name="q", classes=classes))
    task.set_loss(MarginRankingLoss(margin=1))
    output = ModelOutput(outputs={"q": torch.tensor([[2.0], [1.0], [1.0], [2.0]]).view(-1, 2, 1)})
    batch = _pair_batch("q", torch.tensor([1, 0]))
    assert task.compute_loss(output, batch, Stage.TRAIN).loss.item() == 0.0
    task.set_loss(RankNetLoss())
    assert task.compute_loss(output, batch, Stage.TRAIN).loss.item() == pytest.approx(math.log1p(math.exp(-1)))


def test_ranking_task_margin_ranking_exact_mean_and_swap_flip_invariance() -> None:
    # Pair 0: (2, 1), first preferred -> max(0, 1 - (+1)*(2-1)) = 0
    # Pair 1: (-1, 1), first preferred -> max(0, 1 - (+1)*(-1-1)) = 3
    # Mean = 1.5
    scores = torch.tensor([[2.0], [1.0], [-1.0], [1.0]], requires_grad=True)
    targets = torch.tensor([1, 1], dtype=torch.int64)
    batch = _pair_batch("quality", targets)

    task = RankingTask(_hard_target_info())
    task.set_loss(MarginRankingLoss(margin=1.0))
    result = task.compute_loss(ModelOutput(outputs={"quality": scores.view(-1, 2, 1)}), batch, Stage.TRAIN)
    assert result.loss.ndim == 0 and result.loss.dtype is torch.float32
    assert result.loss.item() == pytest.approx(1.5, rel=1e-6)

    result.loss.backward()
    assert scores.grad is not None
    # Active pair 1 sends opposite nonzero gradients to first and second scores.
    assert scores.grad[2].item() == pytest.approx(-0.5, rel=1e-6)
    assert scores.grad[3].item() == pytest.approx(0.5, rel=1e-6)

    # Swapping both images and flipping preferences preserves the loss for both objectives.
    swapped_scores = torch.tensor([[1.0], [2.0], [1.0], [-1.0]])
    flipped_targets = 1 - targets
    swapped_batch = _pair_batch("quality", flipped_targets)

    margin_swapped = task.compute_loss(
        ModelOutput(outputs={"quality": swapped_scores.view(-1, 2, 1)}), swapped_batch, Stage.VAL
    )
    assert margin_swapped.loss.item() == pytest.approx(result.loss.item(), rel=1e-6)

    task.set_loss(RankNetLoss())
    ranknet_orig = task.compute_loss(ModelOutput(outputs={"quality": scores.detach().view(-1, 2, 1)}), batch, Stage.VAL)
    ranknet_swapped = task.compute_loss(
        ModelOutput(outputs={"quality": swapped_scores.view(-1, 2, 1)}), swapped_batch, Stage.VAL
    )
    torch.testing.assert_close(ranknet_orig.loss, ranknet_swapped.loss, rtol=1e-6, atol=1e-6)


def test_ranking_task_probabilistic_targets_accept_1d_and_2d_and_single_row_fp16() -> None:
    task = RankingTask(_prob_target_info())
    task.set_loss(RankNetLoss())

    # Single pair with 2D (1, 1) target and 1D (1,) target match exactly.
    scores = torch.tensor([[2.0], [1.0]], requires_grad=True)
    res_1d = task.compute_loss(
        ModelOutput(outputs={"quality": scores.view(-1, 2, 1)}), _pair_batch("quality", torch.tensor([0.75])), Stage.VAL
    )
    res_2d = task.compute_loss(
        ModelOutput(outputs={"quality": scores.view(-1, 2, 1)}),
        _pair_batch("quality", torch.tensor([[0.75]])),
        Stage.VAL,
    )
    expected = 0.25 + math.log(1.0 + math.exp(-1.0))
    assert res_1d.loss.item() == pytest.approx(expected, rel=1e-6)
    torch.testing.assert_close(res_1d.loss, res_2d.loss, rtol=0.0, atol=0.0)

    # Swapping scores and replacing q with 1 - q preserves RankNet loss.
    swapped = task.compute_loss(
        ModelOutput(outputs={"quality": torch.tensor([[1.0], [2.0]]).view(-1, 2, 1)}),
        _pair_batch("quality", torch.tensor([0.25])),
        Stage.VAL,
    )
    torch.testing.assert_close(res_1d.loss, swapped.loss, rtol=1e-6, atol=1e-6)

    # Opposite FP16 extremes do not overflow under autocast.
    extreme = torch.tensor([[60000.0], [-60000.0]], dtype=torch.float16, requires_grad=True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        extreme_res = task.compute_loss(
            ModelOutput(outputs={"quality": extreme.view(-1, 2, 1)}),
            _pair_batch("quality", torch.tensor([0.0], dtype=torch.float16)),
            Stage.TRAIN,
        )
    assert extreme_res.loss.dtype is torch.float32
    assert extreme_res.loss.item() == pytest.approx(120000.0, rel=1e-5)
    extreme_res.loss.backward()
    assert extreme.grad is not None and torch.isfinite(extreme.grad).all()


def test_ranking_task_deferred_loss_and_failed_switch_preserve_state() -> None:
    task = RankingTask(_prob_target_info())
    with pytest.raises(ConfigError, match=r"quality.*explicit loss"):
        task.set_loss()
    with pytest.raises(ConfigError, match=r"quality.*set_loss"):
        task.compute_loss(
            ModelOutput(outputs={"quality": torch.randn(2, 1)}),
            _pair_batch("quality", torch.tensor([0.5])),
            Stage.TRAIN,
        )

    ranknet = RankNetLoss()
    task.set_loss(ranknet)
    with pytest.raises(ConfigError, match="MarginRankingLoss"):
        task.set_loss(MarginRankingLoss(margin=1.0))
    assert task.loss is ranknet


@pytest.mark.parametrize(
    "bad_target",
    [
        TargetInfo(name="q", classes=("a",)),
        TargetInfo(name="q", classes=("a", "b", "c")),
        TargetInfo(name="q", classes=("second", "first"), num_outputs=2),
        TargetInfo(name="q", classes=("second", "first"), ignore_index=0),
        TargetInfo(name="q", classes=("second", "first"), open_set=True),
        TargetInfo(name="q", classes=("second", "first"), geometry=Geometry.MASK),
        TargetInfo(name="q", num_outputs=1, value_range=(0.0, 2.0)),
        TargetInfo(name="q", num_outputs=2, value_range=(0.0, 1.0)),
        TargetInfo(name="q", num_outputs=1),
    ],
)
def test_ranking_task_rejects_incompatible_target_metadata(bad_target: TargetInfo) -> None:
    with pytest.raises(ConfigError):
        RankingTask(bad_target).set_loss(RankNetLoss())


@pytest.mark.parametrize(
    ("target_info", "bad_loss", "match"),
    [
        (_prob_target_info(), MarginRankingLoss(margin=1.0), "probabilistic"),
        (_hard_target_info(), nn.MarginRankingLoss(), "margin_ranking"),
        (_hard_target_info(), CompositeLoss({"r": RankNetLoss()}), "CompositeLoss"),
        (_hard_target_info(), NTXentLoss(temperature=0.1), "RankingLoss"),
        (_hard_target_info(), nn.CrossEntropyLoss(), "RankingLoss"),
        (_hard_target_info(), nn.MSELoss(), "RankingLoss"),
    ],
)
def test_ranking_task_rejects_incompatible_or_invalid_losses(
    target_info: TargetInfo,
    bad_loss: nn.Module,
    match: str,
) -> None:
    with pytest.raises(ConfigError, match=match):
        RankingTask(target_info).set_loss(bad_loss)


def test_ranking_task_allows_zero_weight_and_rejects_negative_weight() -> None:
    assert RankingTask(_hard_target_info(), weight=0.0).weight == 0.0
    with pytest.raises(ConfigError, match="weight"):
        RankingTask(_hard_target_info(), weight=-1.0)


def test_ranking_task_rejects_invalid_runtime_shapes_or_dtypes() -> None:
    hard_task = RankingTask(_hard_target_info())
    hard_task.set_loss(RankNetLoss())
    scores = torch.randn(4, 1)
    with pytest.raises(DataError, match="int64"):
        hard_task.compute_loss(
            ModelOutput(outputs={"quality": scores.view(-1, 2, 1)}),
            _pair_batch("quality", torch.tensor([0.0, 1.0])),
            Stage.TRAIN,
        )
    with pytest.raises(DataError, match="missing target"):
        hard_task.compute_loss(
            ModelOutput(outputs={"quality": scores.view(-1, 2, 1)}),
            Batch(inputs={"first": torch.zeros(2, 3, 4, 4), "second": torch.zeros(2, 3, 4, 4)}, size=2),
            Stage.TRAIN,
        )
    with pytest.raises(ModelError, match="shape"):
        hard_task.compute_loss(
            ModelOutput(outputs={"quality": torch.randn(2, 1)}),
            _pair_batch("quality", torch.tensor([0, 1], dtype=torch.int64)),
            Stage.TRAIN,
        )

    prob_task = RankingTask(_prob_target_info())
    prob_task.set_loss(RankNetLoss())
    with pytest.raises(DataError, match="floating-point"):
        prob_task.compute_loss(
            ModelOutput(outputs={"quality": scores.view(-1, 2, 1)}),
            _pair_batch("quality", torch.tensor([0, 1], dtype=torch.int64)),
            Stage.TRAIN,
        )
    with pytest.raises(DataError, match=r"\(2,\) or \(2, 1\)"):
        prob_task.compute_loss(
            ModelOutput(outputs={"quality": scores.view(-1, 2, 1)}),
            _pair_batch("quality", torch.ones(2, 2)),
            Stage.TRAIN,
        )


class OrderedMarginLoss(RankingLoss):
    def validate_layout(self, *, num_scores: int | None, target: TargetInfo) -> None:
        if target.has_target or (num_scores is not None and num_scores < 2):
            raise ConfigError("Expected ordered scores without a target.")

    def forward(self, scores: torch.Tensor, target: torch.Tensor | None = None) -> torch.Tensor:
        assert scores.ndim == 2 and target is None
        return (1 - scores[:, :-1] + scores[:, 1:]).relu().mean()


def test_ordered_scores_reject_a_target_even_without_class_or_shape_metadata() -> None:
    with pytest.raises(ConfigError, match="without a target"):
        RankingTask(TargetInfo("quality")).set_loss(OrderedMarginLoss())


def test_ordered_scores_without_targets_and_exact_gradients() -> None:
    task = RankingTask(TargetInfo("quality", has_target=False))
    task.set_loss(OrderedMarginLoss())
    scores = torch.tensor([[4.0, 2.0, 0.0], [2.0, 0.0, 1.0]], requires_grad=True)
    batch = Batch(inputs={}, size=2, targets={"extra": torch.tensor([0, 1])})
    result = task.compute_loss(ModelOutput(outputs={"quality": scores.unsqueeze(-1)}), batch, Stage.TRAIN)
    assert result.loss.item() == 0.5
    result.loss.backward()
    torch.testing.assert_close(scores.grad, torch.tensor([[0.0, 0.0, 0.0], [0.0, -0.25, 0.25]]))
    assert (
        task.compute_loss(ModelOutput(outputs={"quality": -scores.unsqueeze(-1)}), batch, Stage.TRAIN).loss.item()
        == 2.25
    )
    with pytest.raises(DataError, match="unexpected"):
        task.compute_loss(
            ModelOutput(outputs={"quality": scores.unsqueeze(-1)}), _pair_batch("quality", torch.ones(2)), Stage.TRAIN
        )


@pytest.mark.parametrize("loss", [RankNetLoss(), MarginRankingLoss()])
def test_pairwise_losses_require_supervision_and_two_scores(loss: nn.Module) -> None:
    with pytest.raises(ConfigError, match="target"):
        RankingTask(TargetInfo("quality", has_target=False)).set_loss(loss)
    task = RankingTask(_hard_target_info())
    task.set_loss(loss)
    with pytest.raises(ModelError, match="two"):
        task.compute_loss(
            ModelOutput(outputs={"quality": torch.ones(2, 3, 1)}),
            _pair_batch("quality", torch.ones(2, dtype=torch.long)),
            Stage.TRAIN,
        )


def test_margin_receives_unchanged_scores_and_preferences_and_rejects_float_labels() -> None:
    loss = MarginRankingLoss()
    task = RankingTask(_hard_target_info())
    task.set_loss(loss)
    observed: list[tuple[torch.Tensor, ...]] = []
    loss.register_forward_pre_hook(lambda module, args: observed.append(args))
    output = ModelOutput(outputs={"quality": torch.tensor([[[2.0], [1.0]], [[0.0], [3.0]]])})

    task.compute_loss(output, _pair_batch("quality", torch.tensor([1, 0])), Stage.TRAIN)
    assert len(observed) == 1
    torch.testing.assert_close(observed[0], (torch.tensor([[2.0, 1.0], [0.0, 3.0]]), torch.tensor([1, 0])))
    with pytest.raises(DataError, match="int64"):
        task.compute_loss(output, _pair_batch("quality", torch.tensor([1.0, 0.0])), Stage.TRAIN)
    assert len(observed) == 1


def test_project_ranking_receives_the_original_target() -> None:
    target = torch.tensor([[2, 0, 1]], dtype=torch.int32)

    class OrderedLabels(RankingLoss):
        def validate_layout(self, *, num_scores: int | None, target: TargetInfo) -> None:
            assert target.has_target and target.num_outputs == 3

        def forward(self, scores: torch.Tensor, target: torch.Tensor | None = None) -> torch.Tensor:
            assert target is not None
            torch.testing.assert_close(target, torch.tensor([[2, 0, 1]], dtype=torch.int32))
            return (scores * target).sum()

    task = RankingTask(TargetInfo("q", num_outputs=3))
    task.set_loss(OrderedLabels())
    output = ModelOutput(outputs={"q": torch.tensor([[[1.0], [3.0], [2.0]]])})
    assert task.compute_loss(output, Batch(inputs={}, size=1, targets={"q": target}), Stage.TRAIN).loss.item() == 4.0


def test_supervised_ranking_uses_only_its_own_target() -> None:
    task = RankingTask(_hard_target_info())
    task.set_loss(RankNetLoss())
    batch = _pair_batch("quality", torch.tensor([1]))
    batch.targets["extra"] = torch.tensor([0])
    output = ModelOutput({"quality": torch.tensor([[[2.0], [1.0]]])})
    assert task.compute_loss(output, batch, Stage.TRAIN).loss.item() == pytest.approx(0.31326169)


def test_custom_ranking_loss_must_use_mean_reduction() -> None:
    class SumLoss(OrderedMarginLoss):
        reduction = "sum"

    with pytest.raises(ConfigError, match="reduction='mean'"):
        RankingTask(TargetInfo("quality", has_target=False)).set_loss(SumLoss())
