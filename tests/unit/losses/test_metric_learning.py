"""Unit tests for ArcFaceLoss, CosineArcFaceLoss, and CosineHead."""

import math

import pytest
import torch
import torch.nn.functional as F  # noqa: N812

from mlfw.config import ComponentConfig, instantiate
from mlfw.core import ConfigError, DataError, Layout, TensorInfo
from mlfw.losses import ArcFaceLoss, CosineArcFaceLoss, loss_registry
from mlfw.models import CosineHead, head_registry


def test_arcface_margin_zero_matches_scaled_cosine_ce_and_positive_margin_increases_loss() -> None:
    torch.manual_seed(0)
    loss_zero = ArcFaceLoss(num_classes=4, embedding_dim=8, margin=0.0, scale=16.0)
    loss_margin = ArcFaceLoss(num_classes=4, embedding_dim=8, margin=0.5, scale=16.0)
    loss_margin.prototypes.data.copy_(loss_zero.prototypes.data)

    embeddings = torch.randn(6, 8, requires_grad=True)
    labels = torch.tensor([0, 1, 2, 3, 0, 2])
    cosines = F.normalize(embeddings, dim=1) @ F.normalize(loss_zero.prototypes, dim=-1).T

    val_zero = loss_zero(embeddings, labels)
    assert torch.isclose(val_zero, F.cross_entropy(cosines * 16.0, labels), atol=1e-5)

    val_margin = loss_margin(embeddings, labels)
    assert val_margin.item() > val_zero.item()
    val_margin.backward()
    assert embeddings.grad is not None and torch.isfinite(embeddings.grad).all()
    assert loss_margin.prototypes.grad is not None and torch.isfinite(loss_margin.prototypes.grad).all()


def test_arcface_stays_finite_on_converged_bfloat16_and_monotonic_past_pi_minus_margin() -> None:
    loss_fn = ArcFaceLoss(num_classes=3, embedding_dim=4, margin=0.5, scale=32.0)
    # Exact match with prototype 0 (cos == 1.0) under bfloat16 autocast must not produce NaN gradients.
    with torch.no_grad():
        loss_fn.prototypes.copy_(torch.eye(3, 4))
    converged = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.bfloat16, requires_grad=True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        loss = loss_fn(converged, torch.tensor([0]))
    assert torch.isfinite(loss)
    loss.backward()
    assert converged.grad is not None and torch.isfinite(converged.grad).all()

    # Opposite direction and large margin (margin=3.0 across boundary pi - margin) stay strictly monotonic.
    cosine_loss = CosineArcFaceLoss(margin=0.5, scale=16.0)
    mid_angle = math.pi - 0.5
    mid = cosine_loss(torch.tensor([[math.cos(mid_angle), 0.0]]), torch.tensor([0]))
    opposite = cosine_loss(torch.tensor([[-0.999, 0.0]]), torch.tensor([0]))
    assert opposite.item() > mid.item()

    large_margin = CosineArcFaceLoss(margin=3.0, scale=1.0)
    just_before = large_margin(torch.tensor([[math.cos(0.14149), 0.0]]), torch.tensor([0]))
    just_after = large_margin(torch.tensor([[math.cos(0.14169), 0.0]]), torch.tensor([0]))
    assert just_after.item() >= just_before.item()


def test_arcface_ignore_index_soft_target_refusal_and_registry() -> None:
    loss_fn = instantiate(
        ComponentConfig(target="arcface", margin=0.3, scale=32.0),
        loss_registry,
        context={"num_classes": 3, "embedding_dim": 4, "ignore_index": 255},
    )
    assert isinstance(loss_fn, ArcFaceLoss)

    embeddings = torch.randn(3, 4, requires_grad=True)
    all_ignored = loss_fn(embeddings, torch.tensor([255, 255, 255]))
    assert all_ignored.item() == 0.0
    all_ignored.backward()
    assert embeddings.grad is not None and torch.isfinite(embeddings.grad).all()
    assert torch.equal(embeddings.grad, torch.zeros_like(embeddings))

    with pytest.raises(DataError, match="soft targets"):
        loss_fn(embeddings, torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]))

    with pytest.raises(ConfigError, match="margin"):
        ArcFaceLoss(num_classes=3, embedding_dim=4, margin=math.pi)
    with pytest.raises(ConfigError, match="scale"):
        CosineArcFaceLoss(scale=0.0)


@pytest.mark.parametrize(
    ("loss_fn", "inputs"),
    [
        (ArcFaceLoss(num_classes=3, embedding_dim=4, margin=0.3, scale=32.0, ignore_index=255), torch.randn(3, 4)),
        (CosineArcFaceLoss(margin=0.3, scale=32.0, ignore_index=255), torch.randn(3, 3).clamp(-0.99, 0.99)),
    ],
    ids=["arcface", "cosine_arcface"],
)
def test_angular_margin_losses_match_filtered_reference_on_partial_ignore_index(
    loss_fn: ArcFaceLoss | CosineArcFaceLoss, inputs: torch.Tensor
) -> None:
    partial_labels = torch.tensor([0, 255, 2])
    cand_in = inputs.detach().clone().requires_grad_(True)
    ref_in = inputs.detach()[torch.tensor([0, 2])].clone().requires_grad_(True)

    loss_partial = loss_fn(cand_in, partial_labels)
    loss_ref = loss_fn(ref_in, torch.tensor([0, 2]))
    torch.testing.assert_close(loss_partial, loss_ref)

    loss_partial.backward()
    loss_ref.backward()
    assert cand_in.grad is not None and ref_in.grad is not None
    torch.testing.assert_close(cand_in.grad[[0, 2]], ref_in.grad)
    assert torch.equal(cand_in.grad[1], torch.zeros(inputs.shape[1]))


def test_cosine_head_and_cosine_arcface_work_with_2d_and_pooled_4d_features() -> None:
    head = instantiate(
        ComponentConfig(target="cosine", embedding_dim=8, pooling="avg"),
        head_registry,
        in_features=16,
        out_features=5,
    )
    assert isinstance(head, CosineHead)
    head.validate_layout(TensorInfo(Layout.SPATIAL, 16), TensorInfo(Layout.GLOBAL, 5))

    features = torch.randn(3, 16, 4, 4, requires_grad=True)
    cosines = head(features)
    assert cosines.shape == (3, 5)
    assert cosines.min().item() >= -1.0001 and cosines.max().item() <= 1.0001

    loss_fn = instantiate(ComponentConfig(target="cosine_arcface", margin=0.4, scale=32.0), loss_registry)
    assert isinstance(loss_fn, CosineArcFaceLoss)
    loss = loss_fn(cosines, torch.tensor([0, 2, 4]))
    assert torch.isfinite(loss)
    loss.backward()
    assert features.grad is not None and head.prototypes.grad is not None

    # Zero fp16 input must stay finite (no NaN from eps=1e-12 underflowing to 0 in fp16).
    fp16_head = CosineHead(in_features=8, out_features=3).half()
    fp16_out = fp16_head(torch.zeros(2, 8, dtype=torch.float16))
    assert torch.isfinite(fp16_out).all()

    with pytest.raises(ConfigError, match="embedding_dim"):
        CosineHead(in_features=8, out_features=3, embedding_dim=0)
