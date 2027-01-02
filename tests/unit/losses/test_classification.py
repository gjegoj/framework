"""Unit tests for CrossEntropyLoss parity, mixed precision, and edge cases."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F  # noqa: N812

from mlfw.core import ConfigError, DataError, TargetInfo
from mlfw.losses import (
    AsymmetricLoss,
    BinaryCrossEntropyLoss,
    CrossEntropyLoss,
    FocalLoss,
    LogitAdjustmentLoss,
    LogitNormLoss,
    validate_supervised_loss,
)


@pytest.mark.parametrize("use_weight", [False, True])
@pytest.mark.parametrize("label_smoothing", [0.0, 0.1])
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_cross_entropy_hard_targets_match_torch_and_gradients(
    use_weight: bool, label_smoothing: float, reduction: str
) -> None:
    torch.manual_seed(0)
    weight = torch.tensor([0.5, 1.5, 2.0]) if use_weight else None
    logits_cand = torch.randn(5, 3, requires_grad=True)
    logits_ref = logits_cand.detach().clone().requires_grad_(True)
    targets = torch.tensor([0, -100, 2, 1, -100])

    cand = CrossEntropyLoss(weight=weight, ignore_index=-100, reduction=reduction, label_smoothing=label_smoothing)(
        logits_cand, targets
    )
    ref = F.cross_entropy(
        logits_ref, targets, weight=weight, ignore_index=-100, reduction=reduction, label_smoothing=label_smoothing
    )
    torch.testing.assert_close(cand, ref)

    cand.sum().backward()
    ref.sum().backward()
    assert logits_cand.grad is not None and logits_ref.grad is not None
    torch.testing.assert_close(logits_cand.grad, logits_ref.grad)
    assert torch.equal(logits_cand.grad[[1, 4]], torch.zeros(2, 3))


@pytest.mark.parametrize("use_weight", [False, True])
@pytest.mark.parametrize("label_smoothing", [0.0, 0.1])
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_cross_entropy_soft_targets_match_filtered_torch_and_zero_ignored_rows(
    use_weight: bool, label_smoothing: float, reduction: str
) -> None:
    torch.manual_seed(1)
    weight = torch.tensor([0.5, 1.5, 2.0]) if use_weight else None
    logits_cand = torch.randn(4, 3, requires_grad=True)
    logits_ref = logits_cand.detach().clone().requires_grad_(True)
    # Rows 1 and 3 are zeroed ignore rows from MixUp/CutMix.
    soft = torch.tensor([[0.7, 0.3, 0.0], [0.0, 0.0, 0.0], [0.2, 0.5, 0.3], [0.0, 0.0, 0.0]])
    valid = soft.sum(dim=1) > 0.0

    cand = CrossEntropyLoss(weight=weight, ignore_index=255, reduction=reduction, label_smoothing=label_smoothing)(
        logits_cand, soft
    )
    if reduction == "none":
        ref = torch.zeros(4)
        ref[valid] = F.cross_entropy(
            logits_ref[valid], soft[valid], weight=weight, reduction="none", label_smoothing=label_smoothing
        )
    else:
        ref = F.cross_entropy(
            logits_ref[valid], soft[valid], weight=weight, reduction=reduction, label_smoothing=label_smoothing
        )
    torch.testing.assert_close(cand, ref)

    cand.sum().backward()
    ref.sum().backward()
    assert logits_cand.grad is not None and logits_ref.grad is not None
    torch.testing.assert_close(logits_cand.grad, logits_ref.grad)
    assert torch.equal(logits_cand.grad[[1, 3]], torch.zeros(2, 3))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("soft", [False, True])
def test_cross_entropy_all_ignored_returns_zero_with_zero_finite_grads(dtype: torch.dtype, soft: bool) -> None:
    logits = torch.randn(4, 3, dtype=dtype, requires_grad=True)
    targets = torch.zeros(4, 3, dtype=dtype) if soft else torch.full((4,), 255, dtype=torch.long)
    loss_fn = CrossEntropyLoss(ignore_index=255, label_smoothing=0.1)

    with torch.autocast(device_type="cpu", dtype=dtype, enabled=dtype != torch.float32):
        loss = loss_fn(logits, targets)
    assert torch.isfinite(loss)
    assert loss.item() == 0.0
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert torch.equal(logits.grad, torch.zeros_like(logits))


def test_cross_entropy_handles_uint8_targets_with_weights() -> None:
    logits = torch.tensor([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0], [0.5, 1.5, -0.5]], requires_grad=True)
    weight = torch.tensor([0.5, 1.5, 2.0])
    targets = torch.tensor([0, 2, 1], dtype=torch.uint8)

    loss = CrossEntropyLoss(weight=weight)(logits, targets)
    expected = F.cross_entropy(logits, targets.long(), weight=weight)
    torch.testing.assert_close(loss, expected)


@pytest.mark.parametrize("batch_size", [1, 8])
def test_cross_entropy_zero_effective_weight_returns_zero_independent_of_batch_size(batch_size: int) -> None:
    logits = torch.zeros(batch_size, 3, requires_grad=True)
    targets = torch.zeros(batch_size, dtype=torch.long)
    weight = torch.tensor([0.0, 1.0, 1.0])

    loss = CrossEntropyLoss(weight=weight, label_smoothing=0.1)(logits, targets)
    assert loss.item() == 0.0
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert torch.equal(logits.grad, torch.zeros_like(logits))


def test_asymmetric_loss_matches_bce_focal_clip_and_fractional_gamma_fp16() -> None:
    torch.manual_seed(42)
    logits_base = torch.randn(6, 4)
    targets = torch.randint(0, 2, (6, 4)).float()

    # AsymmetricLoss(0, 0, 0) matches BinaryCrossEntropyLoss (loss and gradients).
    logits_asl = logits_base.clone().requires_grad_(True)
    logits_bce = logits_base.clone().requires_grad_(True)
    loss_asl = AsymmetricLoss(gamma_neg=0.0, gamma_pos=0.0, clip=0.0)(logits_asl, targets)
    loss_bce = BinaryCrossEntropyLoss()(logits_bce, targets)
    torch.testing.assert_close(loss_asl, loss_bce)
    loss_asl.backward()
    loss_bce.backward()
    assert logits_asl.grad is not None and logits_bce.grad is not None
    torch.testing.assert_close(logits_asl.grad, logits_bce.grad)

    # AsymmetricLoss(g, g, 0) matches FocalLoss(gamma=g, mode="multilabel") for g = 2.0.
    logits_asl_f = logits_base.clone().requires_grad_(True)
    logits_focal = logits_base.clone().requires_grad_(True)
    loss_asl_f = AsymmetricLoss(gamma_neg=2.0, gamma_pos=2.0, clip=0.0)(logits_asl_f, targets)
    loss_focal = FocalLoss(gamma=2.0, mode="multilabel")(logits_focal, targets)
    torch.testing.assert_close(loss_asl_f, loss_focal)
    loss_asl_f.backward()
    loss_focal.backward()
    assert logits_asl_f.grad is not None and logits_focal.grad is not None
    torch.testing.assert_close(logits_asl_f.grad, logits_focal.grad)

    # With clip=0.05, negative sample with sigmoid(logit) <= clip yields exact 0.0 loss and 0.0 gradient.
    low_neg_logit = torch.tensor([[-5.0]], requires_grad=True)  # sigmoid(-5) ~= 0.0067 <= 0.05
    neg_target = torch.tensor([[0.0]])
    clipped_loss = AsymmetricLoss(gamma_neg=4.0, gamma_pos=1.0, clip=0.05)(low_neg_logit, neg_target)
    assert clipped_loss.item() == 0.0
    clipped_loss.backward()
    assert low_neg_logit.grad is not None
    assert low_neg_logit.grad.item() == 0.0

    # Boundary logit == logit(0.05) and extreme +/-50.0 logits in float16 with fractional gamma.
    boundary = torch.logit(torch.tensor(0.05, dtype=torch.float32)).to(torch.float16)
    extreme_logits = torch.stack(
        [boundary, torch.tensor(50.0, dtype=torch.float16), torch.tensor(-50.0, dtype=torch.float16)]
    ).unsqueeze(1)
    extreme_logits = extreme_logits.repeat(1, 2).detach().requires_grad_(True)
    extreme_targets = torch.tensor([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]], dtype=torch.float16)
    asl_frac = AsymmetricLoss(gamma_neg=0.5, gamma_pos=0.5, clip=0.05)
    with torch.autocast(device_type="cpu", dtype=torch.float16):
        frac_loss = asl_frac(extreme_logits, extreme_targets)
    assert torch.isfinite(frac_loss)
    frac_loss.backward()
    assert extreme_logits.grad is not None
    assert torch.isfinite(extreme_logits.grad).all()


def test_asymmetric_loss_supports_mixup_ignore_index_all_ignored_and_validation() -> None:
    # Binary (B, 1) + MixUp (B, 2) float targets with a zeroed ignore row.
    logits = torch.randn(3, 1, requires_grad=True)
    mixup_targets = torch.tensor([[0.8, 0.2], [0.0, 0.0], [0.1, 0.9]])
    loss_fn = AsymmetricLoss(gamma_neg=2.0, gamma_pos=1.0, clip=0.05, ignore_index=255)
    mixup_loss = loss_fn(logits, mixup_targets)
    assert torch.isfinite(mixup_loss)
    mixup_loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[1, 0].item() == 0.0

    # ignore_index=255 hard targets.
    hard_logits = torch.randn(4, 2, requires_grad=True)
    hard_targets = torch.tensor([[0, 1], [255, 255], [1, 0], [255, 0]])
    hard_loss = loss_fn(hard_logits, hard_targets)
    assert torch.isfinite(hard_loss)
    hard_loss.backward()
    assert hard_logits.grad is not None
    assert torch.equal(hard_logits.grad[1], torch.zeros(2))
    assert hard_logits.grad[3, 0].item() == 0.0

    # All-ignored batch yields exact 0.0 and finite zero grad.
    ign_logits = torch.randn(3, 2, requires_grad=True)
    ign_targets = torch.full((3, 2), 255, dtype=torch.long)
    ign_loss = loss_fn(ign_logits, ign_targets)
    assert ign_loss.item() == 0.0
    ign_loss.backward()
    assert ign_logits.grad is not None
    assert torch.isfinite(ign_logits.grad).all()
    assert torch.equal(ign_logits.grad, torch.zeros_like(ign_logits))

    # Validation errors.
    for kwargs in (
        {"gamma_neg": -0.1},
        {"gamma_pos": float("inf")},
        {"clip": -0.1},
        {"clip": 1.0},
        {"clip": float("nan")},
    ):
        with pytest.raises(ConfigError):
            AsymmetricLoss(**kwargs)  # type: ignore[arg-type]


def test_logit_norm_loss_scale_invariance_zero_row_fp16_4d_mixup_and_validation() -> None:
    torch.manual_seed(7)
    logits = torch.randn(5, 4) + 0.5
    targets = torch.tensor([0, 1, 2, 3, 1])
    loss_fn = LogitNormLoss(temperature=0.04)

    loss_1 = loss_fn(logits, targets)
    loss_10 = loss_fn(10.0 * logits, targets)
    torch.testing.assert_close(loss_1, loss_10)

    # All-zero logit row in float16 yields finite log(C) and exact zero gradient on that row.
    fp16_logits = torch.tensor([[0.0, 0.0, 0.0], [1.0, -2.0, 0.5]], dtype=torch.float16, requires_grad=True)
    fp16_targets = torch.tensor([1, 0])
    with torch.autocast(device_type="cpu", dtype=torch.float16):
        zero_loss = loss_fn(fp16_logits, fp16_targets)
    assert torch.isfinite(zero_loss)
    ref_zero_row = torch.log(torch.tensor(3.0))
    row1_norm = F.normalize(torch.tensor([[1.0, -2.0, 0.5]]), dim=1, eps=1e-7) / 0.04
    ref_row1 = F.cross_entropy(row1_norm, torch.tensor([0]))
    torch.testing.assert_close(zero_loss, 0.5 * (ref_zero_row + ref_row1), atol=1e-2, rtol=1e-2)
    zero_loss.backward()
    assert fp16_logits.grad is not None
    assert torch.isfinite(fp16_logits.grad).all()
    assert torch.equal(fp16_logits.grad[0], torch.zeros(3, dtype=torch.float16))

    # 4D (B, C, H, W) segmentation logits, ignore_index=255.
    seg_loss_fn = LogitNormLoss(temperature=0.1, ignore_index=255)
    seg_logits = torch.randn(2, 3, 4, 4, requires_grad=True)
    seg_targets = torch.randint(0, 3, (2, 4, 4))
    seg_targets[0, 0, :] = 255
    seg_loss = seg_loss_fn(seg_logits, seg_targets)
    assert torch.isfinite(seg_loss)
    seg_loss.backward()
    assert seg_logits.grad is not None and torch.isfinite(seg_logits.grad).all()

    # MixUp soft targets with zeroed ignore row.
    mix_logits = torch.randn(3, 3, requires_grad=True)
    mix_targets = torch.tensor([[0.6, 0.4, 0.0], [0.0, 0.0, 0.0], [0.1, 0.2, 0.7]])
    mix_loss = seg_loss_fn(mix_logits, mix_targets)
    assert torch.isfinite(mix_loss)
    mix_loss.backward()
    assert mix_logits.grad is not None
    assert torch.equal(mix_logits.grad[1], torch.zeros(3))

    # All-ignored batch returns 0.0 with finite grad.
    ign_logits = torch.randn(2, 3, requires_grad=True)
    ign_targets = torch.full((2,), 255, dtype=torch.long)
    ign_loss = seg_loss_fn(ign_logits, ign_targets)
    assert ign_loss.item() == 0.0
    ign_loss.backward()
    assert ign_logits.grad is not None
    assert torch.isfinite(ign_logits.grad).all()
    assert torch.equal(ign_logits.grad, torch.zeros_like(ign_logits))

    # DataError for invalid shapes.
    with pytest.raises(DataError):
        loss_fn(torch.randn(4), torch.tensor([0, 1, 0, 1]))
    with pytest.raises(DataError):
        loss_fn(torch.randn(4, 1), torch.tensor([0, 0, 0, 0]))

    # ConfigError for invalid temperatures.
    for bad_temp in (0.0, -1.0, float("nan"), 1e-45):
        with pytest.raises(ConfigError):
            LogitNormLoss(temperature=bad_temp)


def test_logit_adjustment_loss_matches_shifted_ce_counts_4d_mixup_buffer_and_validation() -> None:
    torch.manual_seed(11)
    logits = torch.randn(5, 3)
    targets = torch.tensor([0, 2, 255, 1, 2])
    priors = torch.tensor([0.7, 0.2, 0.1])

    # tau=0.0 matches CrossEntropyLoss(ignore_index=255, label_smoothing=0.1).
    la_zero = LogitAdjustmentLoss(class_priors=[0.7, 0.2, 0.1], tau=0.0, ignore_index=255, label_smoothing=0.1)
    ce_ref = CrossEntropyLoss(ignore_index=255, label_smoothing=0.1)
    torch.testing.assert_close(la_zero(logits, targets), ce_ref(logits, targets))

    # Matches F.cross_entropy(logits + tau * priors.log(), targets) for tau=1.0 and tau=0.5.
    for tau in (1.0, 0.5):
        la = LogitAdjustmentLoss(class_priors=[0.7, 0.2, 0.1], tau=tau, ignore_index=255)
        ref = F.cross_entropy(logits + tau * priors.log(), targets, ignore_index=255)
        torch.testing.assert_close(la(logits, targets), ref)

    # Raw counts [900, 100] match normalized probabilities [0.9, 0.1] and state_dict stores log_priors.
    la_counts = LogitAdjustmentLoss(class_priors=[900, 100])
    la_probs = LogitAdjustmentLoss(class_priors=[0.9, 0.1])
    assert "log_priors" in la_counts.state_dict()
    torch.testing.assert_close(la_counts.log_priors, la_probs.log_priors)
    logits2 = torch.randn(4, 2)
    targets2 = torch.tensor([0, 1, 0, 1])
    torch.testing.assert_close(la_counts(logits2, targets2), la_probs(logits2, targets2))

    # 4D (B, C, H, W) logits, MixUp soft targets, ignore_index=255, all-ignored, bf16/fp16 autocast.
    la_seg = LogitAdjustmentLoss(class_priors=[0.5, 0.3, 0.2], tau=1.0, ignore_index=255)
    seg_logits = torch.randn(2, 3, 4, 4, requires_grad=True)
    seg_targets = torch.randint(0, 3, (2, 4, 4))
    seg_targets[1, :, 0] = 255
    seg_ref = F.cross_entropy(
        seg_logits + la_seg.log_priors.view(1, 3, 1, 1),
        seg_targets,
        ignore_index=255,
    )
    torch.testing.assert_close(la_seg(seg_logits, seg_targets), seg_ref)

    mix_logits = torch.randn(3, 3, requires_grad=True)
    mix_targets = torch.tensor([[0.5, 0.5, 0.0], [0.0, 0.0, 0.0], [0.2, 0.3, 0.5]])
    mix_loss = la_seg(mix_logits, mix_targets)
    assert torch.isfinite(mix_loss)
    mix_loss.backward()
    assert mix_logits.grad is not None
    assert torch.equal(mix_logits.grad[1], torch.zeros(3))

    ign_logits = torch.randn(3, 3, requires_grad=True)
    ign_loss = la_seg(ign_logits, torch.full((3,), 255, dtype=torch.long))
    assert ign_loss.item() == 0.0
    ign_loss.backward()
    assert ign_logits.grad is not None
    assert torch.isfinite(ign_logits.grad).all()
    assert torch.equal(ign_logits.grad, torch.zeros_like(ign_logits))

    for dtype in (torch.bfloat16, torch.float16):
        ac_logits = torch.randn(4, 3, dtype=dtype, requires_grad=True)
        ac_targets = torch.tensor([0, 1, 2, 0])
        with torch.autocast(device_type="cpu", dtype=dtype):
            ac_loss = la_seg(ac_logits, ac_targets)
        assert torch.isfinite(ac_loss)
        ac_loss.backward()
        assert ac_logits.grad is not None and torch.isfinite(ac_logits.grad).all()

    # DataError for channel mismatch.
    with pytest.raises(DataError):
        la_counts(torch.randn(4, 3), torch.tensor([0, 1, 2, 0]))

    # ConfigError for invalid tau or class_priors.
    for kwargs in (
        {"class_priors": [0.5, 0.5], "tau": -0.1},
        {"class_priors": [0.5, 0.5], "tau": float("inf")},
        {"class_priors": [1.0]},
        {"class_priors": [0.0, 1.0]},
        {"class_priors": [-0.5, 0.5]},
        {"class_priors": [float("nan"), 1.0]},
    ):
        with pytest.raises(ConfigError):
            LogitAdjustmentLoss(**kwargs)


def test_validate_supervised_loss_checks_mode_and_num_classes_for_new_losses() -> None:
    with pytest.raises(ConfigError, match="AsymmetricLoss"):
        validate_supervised_loss(AsymmetricLoss(), context="cls", logit_mode="multiclass")

    for bad_mode in ("binary", "multilabel"):
        with pytest.raises(ConfigError, match="LogitNormLoss"):
            validate_supervised_loss(LogitNormLoss(), context="t", logit_mode=bad_mode)
        with pytest.raises(ConfigError, match="LogitAdjustmentLoss"):
            validate_supervised_loss(LogitAdjustmentLoss([0.5, 0.5]), context="t", logit_mode=bad_mode)

    with pytest.raises(ConfigError, match="LogitAdjustmentLoss"):
        validate_supervised_loss(
            LogitAdjustmentLoss([0.5, 0.5]),
            context="cls",
            logit_mode="multiclass",
            target_info=TargetInfo("cls", classes=("a", "b", "c")),
        )

    # Valid combinations pass silently.
    validate_supervised_loss(AsymmetricLoss(), context="ml", logit_mode="multilabel")
    validate_supervised_loss(AsymmetricLoss(), context="bin", logit_mode="binary")
    validate_supervised_loss(LogitNormLoss(), context="cls", logit_mode="multiclass")
    validate_supervised_loss(
        LogitAdjustmentLoss([0.5, 0.5]),
        context="cls",
        logit_mode="multiclass",
        target_info=TargetInfo("cls", classes=("a", "b")),
    )
