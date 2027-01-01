"""Unit tests for HierarchicalLoss math, tree parsing, validation, state, and task boundaries."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from mlfw.core import Batch, ConfigError, DataError, Geometry, ModelOutput, Stage, TargetInfo
from mlfw.losses import (
    BinaryCrossEntropyLoss,
    CompositeLoss,
    CrossEntropyLoss,
    FocalLoss,
    HierarchicalLoss,
    validate_supervised_loss,
)
from mlfw.tasks import (
    BinaryClassificationTask,
    BinarySegmentationTask,
    ClassificationTask,
    MetricLearningTask,
    MultilabelTask,
    RegressionTask,
    SegmentationTask,
)


def _reference_level_loss_fp64(
    kind: str,
    level_log_p: Tensor,
    level_p: Tensor,
    level_t: Tensor,
    valid: Tensor,
    *,
    is_soft: bool,
    lut: Tensor | None,
    raw_targets: Tensor,
    kwargs: dict[str, Any],
) -> Tensor:
    if kind == "ce":
        w = kwargs.get("weight")
        w64 = None if w is None else torch.as_tensor(w, dtype=torch.float64, device=level_log_p.device)
        ls = float(kwargs.get("label_smoothing", 0.0))
        if is_soft:
            per = F.cross_entropy(level_log_p, level_t, weight=w64, reduction="none", label_smoothing=ls)
            return torch.where(valid, per, 0.0).sum() / valid.sum().clamp_min(1)
        loss_sum = F.cross_entropy(
            level_log_p, level_t, weight=w64, ignore_index=-100, reduction="sum", label_smoothing=ls
        )
        if w64 is None:
            return loss_sum / valid.sum().clamp_min(1)
        assert lut is not None
        idx = lut[torch.where(valid, raw_targets.long(), 0)]
        w_sum = w64[idx].masked_fill(~valid, 0.0).sum()
        return loss_sum.masked_fill(w_sum == 0, 0.0) / w_sum.masked_fill(w_sum == 0, 1.0)

    gamma = float(kwargs.get("gamma", 2.0))
    alpha = kwargs.get("alpha")
    a64 = None if alpha is None else torch.as_tensor(alpha, dtype=torch.float64, device=level_log_p.device)
    if is_soft:
        pt = (level_t * level_p).sum(dim=1)
        weighted = level_t if a64 is None else level_t * a64.view(1, -1, *([1] * (level_log_p.ndim - 2)))
        ce = -(weighted * level_log_p).sum(dim=1)
    else:
        ce = F.cross_entropy(level_log_p, level_t, weight=a64, ignore_index=-100, reduction="none")
        safe_node = torch.where(valid, level_t, 0)
        pt = level_p.gather(1, safe_node.unsqueeze(1)).squeeze(1)
    fw = torch.ones_like(pt) if gamma == 0.0 else (1.0 - pt).clamp_min(1e-7) ** gamma
    return torch.where(valid, fw * ce, 0.0).sum() / valid.sum().clamp_min(1)


def _reference_hierarchical_fp64(
    logits: Tensor,
    targets: Tensor,
    *,
    leaf_classes: tuple[str, ...],
    groups_by_level: list[list[list[int]]],
    criteria: list[tuple[str, float, dict[str, Any]]],
    ignore_index: int = -100,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Independent FP64 reference grouping leaves directly from the full leaf softmax."""
    z = logits.double()
    z = z - z.detach().amax(dim=1, keepdim=True)
    log_p = F.log_softmax(z, dim=1)
    probs = log_p.exp()
    is_soft = targets.is_floating_point()

    total = z.new_zeros(())
    logs: dict[str, Tensor] = {}
    for level_idx, (kind, level_weight, kwargs) in enumerate(criteria):
        groups = groups_by_level[level_idx]
        level_log_p = torch.stack([torch.logsumexp(log_p[:, indices], dim=1) for indices in groups], dim=1)
        level_p = torch.stack([probs[:, indices].sum(dim=1) for indices in groups], dim=1)
        lut: Tensor | None = None
        if is_soft:
            t_float = targets.double()
            level_t = torch.stack([t_float[:, indices].sum(dim=1) for indices in groups], dim=1)
            valid = level_t.sum(dim=1) > 0.0
        else:
            valid = targets != ignore_index
            leaf_to_node = [0] * len(leaf_classes)
            for node_id, indices in enumerate(groups):
                for leaf_idx in indices:
                    leaf_to_node[leaf_idx] = node_id
            lut = torch.tensor(leaf_to_node, dtype=torch.long, device=targets.device)
            level_t = lut[torch.where(valid, targets.long(), 0)].masked_fill(~valid, -100)

        val = _reference_level_loss_fp64(
            kind,
            level_log_p,
            level_p,
            level_t,
            valid,
            is_soft=is_soft,
            lut=lut,
            raw_targets=targets,
            kwargs=kwargs,
        )
        logs[f"l{level_idx}"] = val.detach()
        total = total + level_weight * val
    return total, logs


def test_two_level_hand_derived_values_and_gradients() -> None:
    loss_fn = HierarchicalLoss(
        hierarchy={"cat": ["a", "c"], "dog": ["b"]},
        leaf_classes=("a", "b", "c"),
        levels=[{"species": CrossEntropyLoss()}, {"breed": CrossEntropyLoss()}],
        weights={"species": 0.25},
    )
    logits = torch.zeros((1, 3), dtype=torch.float32, requires_grad=True)
    targets = torch.tensor([2])  # class "c" -> species "cat" (idx 0)

    total, logs = loss_fn.forward_with_components(logits, targets)
    assert set(logs) == {"loss_species", "loss_breed"}
    assert math.isclose(logs["loss_species"].item(), -math.log(2.0 / 3.0), abs_tol=1e-6)
    assert math.isclose(logs["loss_breed"].item(), math.log(3.0), abs_tol=1e-6)
    assert math.isclose(total.item(), math.log(3.0) + 0.25 * math.log(1.5), abs_tol=1e-6)
    assert not logs["loss_species"].requires_grad
    assert not logs["loss_breed"].requires_grad

    total.backward()
    assert logits.grad is not None
    expected_grad = torch.tensor([[7.0 / 24.0, 5.0 / 12.0, -17.0 / 24.0]])
    assert torch.allclose(logits.grad, expected_grad, atol=1e-6)


def test_two_level_4d_mask_with_ignore_index_zero_preserves_group_zero() -> None:
    loss_fn = HierarchicalLoss(
        hierarchy={"cat": ["a", "c"], "dog": ["b"]},
        leaf_classes=("a", "b", "c"),
        ignore_index=0,
        levels=[{"species": CrossEntropyLoss()}, {"breed": CrossEntropyLoss()}],
        weights={"species": 0.25},
    )
    logits = torch.zeros((1, 3, 1, 2), dtype=torch.float32, requires_grad=True)
    mask = torch.tensor([[[2, 0]]])  # pixel 0 is "c" (group 0); pixel 1 is ignored (value 0)

    total, logs = loss_fn.forward_with_components(logits, mask)
    assert math.isclose(logs["loss_species"].item(), -math.log(2.0 / 3.0), abs_tol=1e-6)
    assert math.isclose(logs["loss_breed"].item(), math.log(3.0), abs_tol=1e-6)
    assert math.isclose(total.item(), math.log(3.0) + 0.25 * math.log(1.5), abs_tol=1e-6)

    total.backward()
    assert logits.grad is not None
    assert torch.allclose(logits.grad[0, :, 0, 0], torch.tensor([7.0 / 24.0, 5.0 / 12.0, -17.0 / 24.0]), atol=1e-6)
    assert torch.equal(logits.grad[0, :, 0, 1], torch.zeros(3))


def test_uint8_target_does_not_alias_negative_ignore_index_and_negative_target_raises() -> None:
    g0 = [f"g0_{i}" for i in range(100)]
    g1 = [f"g1_{i}" for i in range(60)]
    classes = tuple(g0 + g1)

    loss_neg_ign = HierarchicalLoss(
        hierarchy={"g0": g0, "g1": g1},
        leaf_classes=classes,
        ignore_index=-100,
        levels=[{"group": CrossEntropyLoss()}, {"item": CrossEntropyLoss()}],
    )
    logits_u8 = torch.zeros((1, 160), requires_grad=True)
    logits_i64 = torch.zeros((1, 160), requires_grad=True)
    loss_u8 = loss_neg_ign(logits_u8, torch.tensor([156], dtype=torch.uint8))
    loss_i64 = loss_neg_ign(logits_i64, torch.tensor([156], dtype=torch.int64))
    loss_u8.backward()
    loss_i64.backward()
    assert torch.allclose(loss_u8, loss_i64, atol=1e-6)
    assert logits_u8.grad is not None and logits_i64.grad is not None
    assert torch.allclose(logits_u8.grad, logits_i64.grad, atol=1e-6)

    loss_pos_ign = HierarchicalLoss(
        hierarchy={"g0": g0, "g1": g1},
        leaf_classes=classes,
        ignore_index=255,
        levels=[{"group": CrossEntropyLoss()}, {"item": CrossEntropyLoss()}],
    )
    with pytest.raises(IndexError):
        loss_pos_ign(torch.zeros((1, 160)), torch.tensor([-100], dtype=torch.int64))


def test_four_level_mixed_ce_and_focal_matches_spec_example() -> None:
    hierarchy = {
        "food": {
            "dairy": {"yogurt": ["greek", "drinking"], "cheese": ["cheddar", "brie"]},
            "bakery": {"bread": ["rye", "wheat"]},
        },
        "drinks": {"cold": {"soda": ["cola", "lemonade"]}},
    }
    leaf_classes = ("greek", "cheddar", "cola", "drinking", "brie", "rye", "wheat", "lemonade")
    loss_fn = HierarchicalLoss(
        hierarchy=hierarchy,
        leaf_classes=leaf_classes,
        levels=[
            {"group": CrossEntropyLoss()},
            {"section": CrossEntropyLoss()},
            {"category": FocalLoss(gamma=1.0)},
            {"subcategory": FocalLoss(gamma=2.0)},
        ],
        weights={"group": 0.2, "section": 0.3, "category": 0.5},
    )
    logits = torch.zeros((1, 8), requires_grad=True)
    targets = torch.tensor([0])  # greek

    total, logs = loss_fn.forward_with_components(logits, targets)
    assert set(logs) == {"loss_group", "loss_section", "loss_category", "loss_subcategory"}
    expected_group = -math.log(6.0 / 8.0)
    expected_section = -math.log(4.0 / 8.0)
    expected_category = (1.0 - 2.0 / 8.0) * (-math.log(2.0 / 8.0))
    expected_sub = ((1.0 - 1.0 / 8.0) ** 2) * (-math.log(1.0 / 8.0))
    expected_total = 0.2 * expected_group + 0.3 * expected_section + 0.5 * expected_category + expected_sub

    assert math.isclose(logs["loss_group"].item(), expected_group, abs_tol=1e-6)
    assert math.isclose(logs["loss_section"].item(), expected_section, abs_tol=1e-6)
    assert math.isclose(logs["loss_category"].item(), expected_category, abs_tol=1e-6)
    assert math.isclose(logs["loss_subcategory"].item(), expected_sub, abs_tol=1e-6)
    assert math.isclose(total.item(), expected_total, abs_tol=1e-6)
    assert math.isclose(loss_fn(logits, targets).item(), expected_total, abs_tol=1e-6)


def test_uneven_tree_preserves_full_partition_mixup_balance_and_duplication() -> None:
    # leaf order: [greek, cheddar, water, drinking, brie, cola]
    # category cut: [yogurt(0,3), cheese(1,4), water(2), cola(5)]
    # group cut:    [food(0,1,3,4), drinks(2,5)]
    hierarchy = {
        "food": {"yogurt": ["greek", "drinking"], "cheese": ["cheddar", "brie"]},
        "drinks": ["water", "cola"],
    }
    leaf_classes = ("greek", "cheddar", "water", "drinking", "brie", "cola")
    loss_fn = HierarchicalLoss(
        hierarchy=hierarchy,
        leaf_classes=leaf_classes,
        levels=[
            {"group": CrossEntropyLoss()},
            {"category": CrossEntropyLoss()},
            {"subcategory": CrossEntropyLoss()},
        ],
        weights={"group": 0.0, "category": 1.0, "subcategory": 1.0},
    )

    # 70/30 MixUp between greek (0) and water (2): category target is [0.7, 0, 0.3, 0].
    logits = torch.randn((1, 6), requires_grad=True)
    soft = torch.tensor([[0.7, 0.0, 0.3, 0.0, 0.0, 0.0]])
    _, logs = loss_fn.forward_with_components(logits, soft)
    log_p = F.log_softmax(logits.double(), dim=1)
    expected_cat = -(0.7 * torch.logsumexp(log_p[0, [0, 3]], dim=0) + 0.3 * log_p[0, 2]).item()
    assert math.isclose(logs["loss_category"].item(), expected_cat, abs_tol=1e-6)

    # 50/50 balanced batch across food/drinks: shift=-log(2) makes P(food)=4*0.5/(4*0.5+2)=0.5, so gradient is 0.
    shift = torch.tensor(-math.log(2.0), requires_grad=True)
    food_mask = torch.tensor([1.0, 1.0, 0.0, 1.0, 1.0, 0.0])
    bal_logits = shift * food_mask.unsqueeze(0).expand(4, 6)
    bal_targets = torch.tensor([0, 1, 2, 5])
    bal_loss = loss_fn(bal_logits, bal_targets)
    bal_loss.backward()
    assert shift.grad is not None
    assert math.isclose(shift.grad.item(), 0.0, abs_tol=1e-6)

    # Duplicating the batch leaves mean loss unchanged.
    dup_loss = loss_fn(bal_logits.detach().repeat(2, 1), bal_targets.repeat(2))
    assert math.isclose(dup_loss.item(), bal_loss.item(), abs_tol=1e-6)


@pytest.mark.parametrize("shape", [(5, 6), (3, 6, 3, 4)])
@pytest.mark.parametrize("is_soft", [False, True])
@pytest.mark.parametrize("scale", [0.0, 1.0, 1000.0])
def test_parity_with_fp64_direct_leaf_reference_on_uneven_tree(
    shape: tuple[int, ...],
    is_soft: bool,
    scale: float,
) -> None:
    torch.manual_seed(42)
    hierarchy = {
        "food": {"yogurt": ["greek", "drinking"], "cheese": ["cheddar", "brie"]},
        "drinks": ["water", "cola"],
    }
    leaf_classes = ("greek", "cheddar", "water", "drinking", "brie", "cola")
    groups_by_level = [
        [[0, 1, 3, 4], [2, 5]],
        [[0, 3], [1, 4], [2], [5]],
        [[0], [1], [2], [3], [4], [5]],
    ]
    # Note first-appearance ordering at category level: yogurt, cheese, water, cola.
    w_cat = torch.tensor([1.0, 2.0, 0.5, 1.5])
    a_leaf = [0.5, 1.0, 1.5, 0.8, 1.2, 2.0]
    loss_fn = HierarchicalLoss(
        hierarchy=hierarchy,
        leaf_classes=leaf_classes,
        ignore_index=255,
        levels=[
            {"group": CrossEntropyLoss(label_smoothing=0.1)},
            {"category": CrossEntropyLoss(weight=w_cat)},
            {"subcategory": FocalLoss(gamma=1.5, alpha=a_leaf)},
        ],
        weights={"group": 0.2, "category": 0.5, "subcategory": 1.0},
    )
    criteria: list[tuple[str, float, dict[str, Any]]] = [
        ("ce", 0.2, {"label_smoothing": 0.1}),
        ("ce", 0.5, {"weight": w_cat}),
        ("focal", 1.0, {"gamma": 1.5, "alpha": a_leaf}),
    ]

    logits = torch.randn(shape) * scale
    logits_mod = logits.clone().requires_grad_(True)
    logits_ref = logits.clone().double().requires_grad_(True)

    if is_soft:
        if logits.ndim == 4:
            pytest.skip("Segmentation uses integer masks only.")
        probs = torch.rand(shape)
        probs = probs / probs.sum(dim=1, keepdim=True)
        probs[0] = 0.0  # zeroed MixUp row
        targets = probs
    else:
        t_shape = (shape[0], *shape[2:])
        targets = torch.randint(0, 6, t_shape)
        targets[0] = 255  # ignored item / image

    mod_loss = loss_fn(logits_mod, targets)
    mod_loss.backward()
    ref_loss, _ = _reference_hierarchical_fp64(
        logits_ref,
        targets,
        leaf_classes=leaf_classes,
        groups_by_level=groups_by_level,
        criteria=criteria,
        ignore_index=255,
    )
    ref_loss.backward()

    assert torch.isfinite(mod_loss)
    assert logits_mod.grad is not None and logits_ref.grad is not None
    assert torch.isfinite(logits_mod.grad).all()
    assert torch.allclose(mod_loss.double(), ref_loss, atol=2e-4, rtol=1e-4)
    assert torch.allclose(logits_mod.grad.double(), logits_ref.grad, atol=5e-5, rtol=1e-4)


def test_large_constant_shift_and_bf16_autocast_and_all_ignored_targets() -> None:
    cat_breeds = [f"cat_{i}" for i in range(12)]
    dog_breeds = [f"dog_{i}" for i in range(25)]
    leaf_classes = tuple(cat_breeds + dog_breeds)
    loss_fn = HierarchicalLoss(
        hierarchy={"cat": cat_breeds, "dog": dog_breeds},
        leaf_classes=leaf_classes,
        ignore_index=255,
        levels=[{"species": CrossEntropyLoss()}, {"breed": CrossEntropyLoss()}],
    )
    # Without initial max-centering, 1e8 in FP32 collapses log(12) vs log(25).
    big_logits = torch.full((1, 37), 1e8, requires_grad=True)
    loss = loss_fn(big_logits, torch.tensor([0]))
    expected = math.log(37.0) + math.log(37.0 / 12.0)
    assert math.isclose(loss.item(), expected, abs_tol=1e-4)

    # BF16 autocast produces finite scalar and gradients.
    bf_logits = torch.randn((4, 37), requires_grad=True)
    bf_targets = torch.tensor([0, 5, 15, 255])
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        bf_loss = loss_fn(bf_logits, bf_targets)
    bf_loss.backward()
    assert torch.isfinite(bf_loss)
    assert bf_logits.grad is not None and torch.isfinite(bf_logits.grad).all()

    # All-ignored hard 4D and soft 2D batches yield exact 0 with zero finite gradients.
    logits_4d = torch.randn((2, 37, 4, 4), requires_grad=True)
    all_ign = torch.full((2, 4, 4), 255, dtype=torch.long)
    zero_hard = loss_fn(logits_4d, all_ign)
    zero_hard.backward()
    assert zero_hard.item() == 0.0
    assert logits_4d.grad is not None and torch.equal(logits_4d.grad, torch.zeros_like(logits_4d))

    logits_2d = torch.randn((2, 37), requires_grad=True)
    zero_soft = loss_fn(logits_2d, torch.zeros((2, 37)))
    zero_soft.backward()
    assert zero_soft.item() == 0.0
    assert logits_2d.grad is not None and torch.equal(logits_2d.grad, torch.zeros_like(logits_2d))


def test_leaf_only_weight_matches_standalone_criterion() -> None:
    for leaf_loss, hier_leaf in (
        (CrossEntropyLoss(label_smoothing=0.1), CrossEntropyLoss(label_smoothing=0.1)),
        (FocalLoss(gamma=2.0), FocalLoss(gamma=2.0)),
    ):
        hier = HierarchicalLoss(
            hierarchy={"cat": ["a", "c"], "dog": ["b"]},
            leaf_classes=("a", "b", "c"),
            levels=[{"species": CrossEntropyLoss()}, {"breed": hier_leaf}],
            weights={"species": 0.0, "breed": 1.0},
        )
        raw = torch.randn((4, 3))
        x1 = raw.clone().requires_grad_(True)
        x2 = raw.clone().requires_grad_(True)
        y = torch.tensor([0, 2, 1, 0])
        l1 = hier(x1, y)
        l2 = leaf_loss(x2, y)
        l1.backward()
        l2.backward()
        assert torch.allclose(l1, l2, atol=1e-6)
        assert x1.grad is not None and x2.grad is not None
        assert torch.allclose(x1.grad, x2.grad, atol=1e-6)


def test_hierarchy_branch_permutation_duplicate_internal_names_and_json(tmp_path: Path) -> None:
    tree_a = {
        "food": {"dairy": {"other": ["a", "b"]}, "bakery": {"other": ["c", "d"]}},
        "drinks": {"cold": {"other": ["e", "unused_leaf"]}},
    }
    tree_b = {
        "drinks": {"cold": {"other": ["unused_leaf", "e"]}},
        "food": {"bakery": {"other": ["d", "c"]}, "dairy": {"other": ["b", "a"]}},
    }
    json_path = tmp_path / "taxonomy.json"
    json_path.write_text(json.dumps(tree_a), encoding="utf-8")

    classes = ("a", "c", "e", "b", "d")

    def make_levels() -> list[dict[str, nn.Module]]:
        return [
            {"group": CrossEntropyLoss()},
            {"section": CrossEntropyLoss()},
            {"category": CrossEntropyLoss()},
            {"item": CrossEntropyLoss()},
        ]

    weights = {"group": 0.2, "section": 0.3, "category": 0.5, "item": 1.0}
    loss_a = HierarchicalLoss(hierarchy=tree_a, leaf_classes=classes, levels=make_levels(), weights=weights)
    loss_b = HierarchicalLoss(hierarchy=tree_b, leaf_classes=classes, levels=make_levels(), weights=weights)
    loss_j = HierarchicalLoss(hierarchy=json_path, leaf_classes=classes, levels=make_levels(), weights=weights)

    logits = torch.randn((4, 5))
    targets = torch.tensor([0, 1, 2, 4])
    assert torch.allclose(loss_a(logits, targets), loss_b(logits, targets), atol=1e-6)
    assert torch.allclose(loss_a(logits, targets), loss_j(logits, targets), atol=1e-6)
    # Three distinct "other" categories must NOT merge.
    assert loss_a._level_counts[2] == 3


def test_single_active_root_node_rules() -> None:
    tree = {"only_group": ["a", "b"]}
    ce_loss = HierarchicalLoss(
        hierarchy=tree,
        leaf_classes=("a", "b"),
        levels=[{"group": CrossEntropyLoss()}, {"leaf": CrossEntropyLoss()}],
    )
    _, logs = ce_loss.forward_with_components(torch.randn((2, 2)), torch.tensor([0, 1]))
    assert logs["loss_group"].item() == 0.0

    with pytest.raises(ConfigError, match="at least 2 active nodes"):
        HierarchicalLoss(
            hierarchy=tree,
            leaf_classes=("a", "b"),
            levels=[{"group": CrossEntropyLoss()}, {"leaf": CrossEntropyLoss()}],
            weights={"group": 1.0, "leaf": 0.0},
        )

    with pytest.raises(ConfigError, match="at least 2 nodes"):
        HierarchicalLoss(
            hierarchy=tree,
            leaf_classes=("a", "b"),
            levels=[{"group": FocalLoss()}, {"leaf": CrossEntropyLoss()}],
        )


def test_buffers_absent_from_state_dict_and_follow_device() -> None:
    loss_fn = HierarchicalLoss(
        hierarchy={"food": {"dairy": ["a", "b"]}, "drinks": ["c"]},
        leaf_classes=("a", "b", "c"),
        levels=[{"group": CrossEntropyLoss()}, {"category": CrossEntropyLoss()}, {"item": CrossEntropyLoss()}],
    )
    assert loss_fn.state_dict() == {}
    if torch.backends.mps.is_available():
        loss_fn.to("mps")
        assert loss_fn.get_buffer("_parent_1").device.type == "mps"
        assert loss_fn.get_buffer("_parent_2").device.type == "mps"
        total = loss_fn(torch.randn((2, 3), device="mps"), torch.tensor([0, 2], device="mps"))
        assert total.device.type == "mps"


def test_validation_errors_for_hierarchy_files_levels_and_criteria(tmp_path: Path) -> None:
    two_levels: list[dict[str, nn.Module]] = [{"g": CrossEntropyLoss()}, {"l": CrossEntropyLoss()}]

    yaml_file = tmp_path / "taxonomy.yaml"
    yaml_file.write_text("cat: [a, b]\n", encoding="utf-8")
    with pytest.raises(
        ConfigError,
        match=r"unsupported hierarchy file .*taxonomy\.yaml.*Use a \.json file or provide a YAML hierarchy",
    ):
        HierarchicalLoss(hierarchy=yaml_file, leaf_classes=("a", "b"), levels=two_levels)

    yml_file = tmp_path / "taxonomy.yml"
    yml_file.write_text("cat: [a, b]\n", encoding="utf-8")
    with pytest.raises(ConfigError, match=r"unsupported hierarchy file"):
        HierarchicalLoss(hierarchy=yml_file, leaf_classes=("a", "b"), levels=two_levels)

    missing_json = tmp_path / "missing.json"
    with pytest.raises(ConfigError, match=r"failed to read hierarchy file .*missing\.json"):
        HierarchicalLoss(hierarchy=missing_json, leaf_classes=("a", "b"), levels=two_levels)

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ConfigError, match=r"invalid JSON in hierarchy file .*bad\.json"):
        HierarchicalLoss(hierarchy=bad_json, leaf_classes=("a", "b"), levels=two_levels)

    base_tree = {"cat": ["a", "c"], "dog": ["b"]}
    float_ce = CrossEntropyLoss(ignore_index=-100.0)  # type: ignore[arg-type]
    float_focal = FocalLoss(ignore_index=-100.0)  # type: ignore[arg-type]
    mixed_keys: Any = [{1: CrossEntropyLoss(), "abc": CrossEntropyLoss()}, {"l": CrossEntropyLoss()}]
    dict_levels: Any = {"g": CrossEntropyLoss(), "l": CrossEntropyLoss()}
    non_mapping_level: Any = ["g", {"l": CrossEntropyLoss()}]
    cases: list[tuple[Any, str]] = [
        (lambda: HierarchicalLoss({"cat": ["a"], "dog": ["a", "b"]}, two_levels, ("a", "b")), "duplicate leaf"),
        (lambda: HierarchicalLoss(base_tree, two_levels, ("a", "b", "d")), "missing from hierarchy"),
        (lambda: HierarchicalLoss(base_tree, [{"g": CrossEntropyLoss()}], ("a", "b", "c")), "expected 2 levels"),
        (lambda: HierarchicalLoss(base_tree, dict_levels, ("a", "b", "c")), "ordered sequence of single-key mappings"),
        (lambda: HierarchicalLoss(base_tree, non_mapping_level, ("a", "b", "c")), r"levels\[0\] must be a single-key"),
        (lambda: HierarchicalLoss(base_tree, mixed_keys, ("a", "b", "c")), r"\[1, 'abc'\]"),
        (
            lambda: HierarchicalLoss(
                base_tree, [{"g": CrossEntropyLoss()}, {"g": CrossEntropyLoss()}], ("a", "b", "c")
            ),
            "duplicate level name",
        ),
        (
            lambda: HierarchicalLoss(
                base_tree, [{"g": nn.CrossEntropyLoss()}, {"l": CrossEntropyLoss()}], ("a", "b", "c")
            ),
            "CrossEntropyLoss or FocalLoss",
        ),
        (
            lambda: HierarchicalLoss(
                base_tree, [{"g": BinaryCrossEntropyLoss()}, {"l": CrossEntropyLoss()}], ("a", "b", "c")
            ),
            "CrossEntropyLoss or FocalLoss",
        ),
        (
            lambda: HierarchicalLoss(
                base_tree, [{"g": CrossEntropyLoss(ignore_index=255)}, {"l": CrossEntropyLoss()}], ("a", "b", "c")
            ),
            "ignore_index=-100",
        ),
        (
            lambda: HierarchicalLoss(base_tree, [{"g": float_ce}, {"l": CrossEntropyLoss()}], ("a", "b", "c")),
            "ignore_index=-100",
        ),
        (
            lambda: HierarchicalLoss(base_tree, [{"g": float_focal}, {"l": CrossEntropyLoss()}], ("a", "b", "c")),
            "ignore_index=-100",
        ),
        (
            lambda: HierarchicalLoss(
                base_tree, [{"g": CrossEntropyLoss(reduction="sum")}, {"l": CrossEntropyLoss()}], ("a", "b", "c")
            ),
            "reduction='mean'",
        ),
        (
            lambda: HierarchicalLoss(
                base_tree, [{"g": CrossEntropyLoss(weight=torch.ones(3))}, {"l": CrossEntropyLoss()}], ("a", "b", "c")
            ),
            r"weight shape must be \(2,\)",
        ),
        (
            lambda: HierarchicalLoss(
                base_tree, [{"g": FocalLoss(mode="binary")}, {"l": CrossEntropyLoss()}], ("a", "b", "c")
            ),
            "mode='multiclass'",
        ),
        (
            lambda: HierarchicalLoss(
                base_tree, [{"g": FocalLoss(alpha=[1.0, 2.0, 3.0])}, {"l": CrossEntropyLoss()}], ("a", "b", "c")
            ),
            r"alpha shape must be \(2,\)",
        ),
        (
            lambda: HierarchicalLoss(
                base_tree, [{"a.b": CrossEntropyLoss()}, {"l": CrossEntropyLoss()}], ("a", "b", "c")
            ),
            "invalid or reserved",
        ),
        (
            lambda: HierarchicalLoss(
                base_tree, [{"a/b": CrossEntropyLoss()}, {"l": CrossEntropyLoss()}], ("a", "b", "c")
            ),
            "invalid level name",
        ),
        (
            lambda: HierarchicalLoss(
                base_tree, [{"a b": CrossEntropyLoss()}, {"l": CrossEntropyLoss()}], ("a", "b", "c")
            ),
            "invalid level name",
        ),
        (
            lambda: HierarchicalLoss(
                base_tree, [{"training": CrossEntropyLoss()}, {"l": CrossEntropyLoss()}], ("a", "b", "c")
            ),
            "invalid or reserved",
        ),
        (
            lambda: HierarchicalLoss(base_tree, two_levels, ("a", "b", "c"), weights={"g": 0.0, "l": 0.0}),
            "positive weight",
        ),
        (
            lambda: HierarchicalLoss(base_tree, two_levels, ("a", "b", "c"), weights={"unknown": 1.0}),
            "unknown level",
        ),
    ]
    for factory, pattern in cases:
        with pytest.raises(ConfigError, match=pattern):
            factory()

    loss_fn = HierarchicalLoss(base_tree, two_levels, ("a", "b", "c"))
    with pytest.raises(DataError, match="expected outputs"):
        loss_fn(torch.randn((2, 4)), torch.tensor([0, 1]))
    with pytest.raises(DataError, match="hard targets shape"):
        loss_fn(torch.randn((2, 3)), torch.tensor([[0], [1]]))
    with pytest.raises(DataError, match="soft targets shape"):
        loss_fn(torch.randn((2, 3)), torch.zeros((2, 2)))


def test_task_boundaries_validate_supervised_loss_and_custom_module() -> None:
    def make_loss(classes: tuple[str, ...] = ("a", "b", "c"), ignore_index: int = -100) -> HierarchicalLoss:
        return HierarchicalLoss(
            hierarchy={"cat": ["a", "c"], "dog": ["b"]},
            leaf_classes=classes,
            ignore_index=ignore_index,
            levels=[{"species": CrossEntropyLoss()}, {"breed": CrossEntropyLoss()}],
            weights={"species": 0.25},
        )

    cls_task = ClassificationTask(TargetInfo("breed", classes=("a", "b", "c")), weight=2.0)
    cls_task.set_loss(make_loss())
    result = cls_task.compute_loss(
        ModelOutput({"breed": torch.zeros((1, 3), requires_grad=True)}),
        Batch({}, size=1, targets={"breed": torch.tensor([2])}),
        Stage.TRAIN,
    )
    assert set(result.logs) == {"loss_species", "loss_breed"}
    assert math.isclose(result.loss.item(), math.log(3.0) + 0.25 * math.log(1.5), abs_tol=1e-6)

    seg_task = SegmentationTask(TargetInfo("mask", geometry=Geometry.MASK, classes=("a", "b", "c"), ignore_index=0))
    seg_task.set_loss(make_loss(ignore_index=0))
    seg_res = seg_task.compute_loss(
        ModelOutput({"mask": torch.zeros((1, 3, 1, 2), requires_grad=True)}),
        Batch({}, size=1, targets={"mask": torch.tensor([[[2, 0]]])}),
        Stage.TRAIN,
    )
    assert set(seg_res.logs) == {"loss_species", "loss_breed"}

    # Wrong class order and ignore_index mismatches are rejected (direct and inside CompositeLoss).
    with pytest.raises(ConfigError, match="leaf_classes"):
        cls_task.set_loss(make_loss(classes=("a", "c", "b")))
    with pytest.raises(ConfigError, match="ignore_index"):
        seg_task.set_loss(make_loss(ignore_index=-100))
    with pytest.raises(ConfigError, match="ignore_index"):
        cls_task.set_loss(CompositeLoss({"ce": CrossEntropyLoss(), "h": make_loss(ignore_index=0)}))

    # Non-multiclass tasks reject HierarchicalLoss both directly and inside CompositeLoss.
    incompatible_tasks = [
        BinaryClassificationTask(TargetInfo("y", classes=("a", "b"))),
        BinarySegmentationTask(TargetInfo("m", geometry=Geometry.MASK, classes=("a", "b"))),
        MultilabelTask(TargetInfo("ml", classes=("a", "b", "c"), num_outputs=3)),
        MetricLearningTask(TargetInfo("id", classes=("a", "b", "c")), embedding_dim=8),
        RegressionTask(TargetInfo("reg", num_outputs=1)),
    ]
    for task in incompatible_tasks:
        with pytest.raises(ConfigError, match="HierarchicalLoss"):
            task.set_loss(make_loss())
        with pytest.raises(ConfigError, match="HierarchicalLoss"):
            task.set_loss(CompositeLoss({"ce": CrossEntropyLoss(), "h": make_loss()}))

    # Direct validate_supervised_loss resolves binary and logit_mode into one mode and rejects conflicts.
    with pytest.raises(ConfigError, match="HierarchicalLoss"):
        validate_supervised_loss(make_loss(), context="bin", binary=True)
    with pytest.raises(ConfigError, match="BCEWithLogitsLoss"):
        validate_supervised_loss(nn.BCEWithLogitsLoss(), context="bin", logit_mode="binary")
    with pytest.raises(ConfigError, match="conflicting validation flags"):
        validate_supervised_loss(CrossEntropyLoss(), context="bin", binary=True, logit_mode="multiclass")

    # Custom nn.Module with an incompatible forward_with_components signature must NOT be intercepted.
    class CustomWithMethod(nn.Module):
        def forward(self, x: Tensor, y: Tensor) -> Tensor:
            return F.cross_entropy(x, y)

        def forward_with_components(self, x: Tensor, y: Tensor, source: str) -> tuple[Tensor, dict[str, Tensor]]:
            raise AssertionError(f"Should not be called (source={source})")

    custom_task = ClassificationTask(TargetInfo("breed", classes=("a", "b", "c")))
    custom_task.set_loss(CustomWithMethod())
    custom_res = custom_task.apply_loss(torch.zeros((2, 3)), torch.tensor([0, 1]))
    assert custom_res.logs == {}
    assert math.isclose(custom_res.loss.item(), math.log(3.0), abs_tol=1e-6)
