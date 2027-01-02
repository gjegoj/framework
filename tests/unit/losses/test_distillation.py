"""Numerics and input contracts of the two distillation losses."""

import math
from typing import Literal

import pytest
import segmentation_models_pytorch as smp
import torch
from torch import Tensor, nn

from mlfw.core import ConfigError, ModelError
from mlfw.losses import (
    CompositeLoss,
    CosineDistanceLoss,
    DistillationLoss,
    LogitKLLoss,
    loss_registry,
    validate_distillation_loss,
    validate_supervised_loss,
)


@pytest.mark.parametrize(
    ("name", "loss"), [("logit_kl", LogitKLLoss("binary")), ("cosine_distance", CosineDistanceLoss())]
)
def test_distillation_losses_are_registered_but_cannot_be_supervised(name: str, loss: nn.Module) -> None:
    assert loss_registry.get(name) is type(loss)
    with pytest.raises(ConfigError, match=type(loss).__name__):
        validate_supervised_loss(loss, context="task")
    with pytest.raises(ConfigError, match=r"loss\.losses\.invalid"):
        validate_supervised_loss(CompositeLoss({"valid": nn.MSELoss(), "invalid": loss}), context="task")


def test_custom_distillation_loss_contract_and_incompatible_losses() -> None:
    class CustomDistillLoss(DistillationLoss):
        def forward(self, student: Tensor, teacher: Tensor) -> Tensor:
            return (student - teacher).abs().mean()

    custom = CustomDistillLoss()
    validate_distillation_loss(custom, path="distillation.terms.custom.loss")
    with pytest.raises(ConfigError, match="CustomDistillLoss"):
        validate_supervised_loss(custom, context="task")

    with pytest.raises(ConfigError, match=r"DiceLoss.*DistillationLoss"):
        validate_distillation_loss(smp.losses.DiceLoss(mode="multiclass"), path="distillation.terms.bad.loss")
    with pytest.raises(ConfigError, match=r"KLDivLoss.*logit_kl"):
        validate_distillation_loss(nn.KLDivLoss(), path="distillation.terms.bad.loss")


def test_multiclass_kl_matches_teacher_to_student_divergence_and_gradient() -> None:
    # At T=2 the teacher predicts [0.75, 0.25] and the student predicts [0.5, 0.5].
    student = torch.zeros(1, 2, requires_grad=True)
    teacher = torch.tensor([[2.0 * math.log(3), 0.0]])
    loss = LogitKLLoss(mode="multiclass", temperature=2)(student, teacher)
    assert loss.item() == pytest.approx(4 * (0.75 * math.log(1.5) + 0.25 * math.log(0.5)))
    loss.backward()
    torch.testing.assert_close(student.grad, torch.tensor([[-0.5, 0.5]]))


@pytest.mark.parametrize(("mode", "channels"), [("binary", 1), ("multilabel", 3)])
def test_bernoulli_kl_matches_independent_two_class_distributions(
    mode: Literal["multiclass", "binary", "multilabel"], channels: int
) -> None:
    student = torch.tensor([[-2.0, 0.5, 1.0], [1.0, -0.5, 3.0]])[:, :channels].requires_grad_()
    teacher = torch.tensor([[3.0, 1.0, -2.0], [-1.0, 1.5, -0.5]])[:, :channels]
    zero = torch.zeros_like(student)
    expected = LogitKLLoss("multiclass", 4)(
        torch.stack((zero, student), dim=-1).flatten(0, 1),
        torch.stack((zero, teacher), dim=-1).flatten(0, 1),
    )
    loss = LogitKLLoss(mode, 4)(student, teacher)
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert student.grad is not None
    assert torch.all(student.grad.sign() == (student - teacher).sign())


@pytest.mark.parametrize(("mode", "channels"), [("multiclass", 3), ("binary", 1), ("multilabel", 3)])
def test_kl_does_not_scale_with_pixel_count(mode: Literal["multiclass", "binary", "multilabel"], channels: int) -> None:
    student = torch.tensor([[1.0, 2.0, -1.0], [-2.0, 3.0, 1.0]])[:, :channels]
    teacher = -student
    loss = LogitKLLoss(mode)
    dense = student[..., None, None].expand(-1, -1, 2, 4)
    torch.testing.assert_close(loss(dense, -dense), loss(student, teacher))
    torch.testing.assert_close(loss(dense, dense), torch.zeros(()))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(("mode", "channels"), [("multiclass", 2), ("binary", 1), ("multilabel", 2)])
def test_kl_extreme_logits_have_finite_mixed_precision_gradients(
    dtype: torch.dtype, mode: Literal["multiclass", "binary", "multilabel"], channels: int
) -> None:
    student = torch.tensor([[60000.0, -60000.0]], dtype=dtype)[:, :channels].requires_grad_()
    teacher = -student.detach()
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        loss = LogitKLLoss(mode)(student, teacher)
    assert loss.dtype == torch.float32 and torch.isfinite(loss)
    loss.backward()
    assert student.grad is not None and torch.isfinite(student.grad).all()
    assert student.grad[0, 0] > 0


def test_cosine_distance_compares_channels_at_each_pixel() -> None:
    student = torch.tensor([[[[1.0, 2.0, 3.0]], [[0.0, 0.0, 0.0]]]])
    teacher = torch.tensor([[[[2.0, 0.0, -2.0]], [[0.0, 3.0, 0.0]]]])
    loss = CosineDistanceLoss()
    # The three directions are identical, orthogonal and opposite.
    torch.testing.assert_close(loss(student, teacher), torch.tensor(1.0))
    torch.testing.assert_close(loss(student, student), torch.tensor(0.0))


@pytest.mark.parametrize("magnitude", [0.0, 1e-7])
def test_cosine_distance_preserves_finite_fp16_gradients_near_zero(magnitude: float) -> None:
    student = torch.tensor([[0.0, magnitude]], dtype=torch.float16, requires_grad=True)
    teacher = torch.tensor([[1.0, 0.0]], dtype=torch.float16)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        loss = CosineDistanceLoss()(student, teacher)
    torch.testing.assert_close(loss, torch.tensor(1.0))
    loss.backward()
    assert student.grad is not None and torch.isfinite(student.grad).all()
    assert student.grad[0, 0] < 0


@pytest.mark.parametrize("temperature", [-1, 0, float("nan"), float("inf"), 1e-40, 1e40])
def test_kl_rejects_invalid_temperature(temperature: float) -> None:
    with pytest.raises(ConfigError, match="temperature"):
        LogitKLLoss("binary", temperature)


def test_kl_requires_explicit_mode_with_compatible_channel_count() -> None:
    with pytest.raises(ModelError, match="multiclass"):
        LogitKLLoss("multiclass")(torch.ones(2, 1), torch.ones(2, 1))
    with pytest.raises(ModelError, match="binary"):
        LogitKLLoss("binary")(torch.ones(2, 2), torch.ones(2, 2))


@pytest.mark.parametrize("loss", [CosineDistanceLoss(), LogitKLLoss("multiclass")])
def test_distillation_rejects_broadcasting_tokens_and_integer_targets(loss: nn.Module) -> None:
    with pytest.raises(ModelError, match=r"\(2, 3\).*\(1, 3\)"):
        loss(torch.ones(2, 3), torch.ones(1, 3))
    with pytest.raises(ModelError, match="floating"):
        loss(torch.ones(2, 3), torch.ones(2, 3, dtype=torch.int64))
    with pytest.raises(ModelError, match=r"\(2, 3, 4\)"):
        loss(torch.ones(2, 3, 4), torch.ones(2, 3, 4))
    with pytest.raises(ModelError, match="device"):
        loss(torch.ones(2, 3), torch.ones(2, 3, device="meta"))
