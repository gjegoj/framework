"""Unit tests for strict and partial-prefix checkpoint weight loading."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import nn

from mlfw.core import ConfigError
from mlfw.models import load_weights


class _TwoHeadModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Linear(4, 3)
        self.heads = nn.ModuleDict({"old_task": nn.Linear(3, 2), "new_task": nn.Linear(3, 5)})


def test_load_weights_allow_missing_prefixes_stays_strict_for_other_keys(tmp_path: Path) -> None:
    torch.manual_seed(0)
    base = _TwoHeadModel()
    base_state = {f"model.{k}": v.clone() for k, v in base.state_dict().items() if not k.startswith("heads.new_task.")}
    ckpt = tmp_path / "base.ckpt"
    torch.save({"state_dict": base_state}, ckpt)

    target = _TwoHeadModel()
    initial_new_weight = target.state_dict()["heads.new_task.weight"].clone()

    # Without allow_missing_prefixes, missing new_task fails strictly.
    with pytest.raises(ConfigError, match=r"missing .*heads\.new_task"):
        load_weights(target, ckpt)

    # With allow_missing_prefixes=("heads.new_task",), encoder and old_task load strictly and new_task stays fresh.
    load_weights(target, ckpt, allow_missing_prefixes=("heads.new_task",))
    torch.testing.assert_close(target.encoder.weight, base.encoder.weight)
    torch.testing.assert_close(target.state_dict()["heads.old_task.weight"], base.state_dict()["heads.old_task.weight"])
    torch.testing.assert_close(target.state_dict()["heads.new_task.weight"], initial_new_weight)

    # Allowing a different prefix still catches missing heads.new_task keys.
    with pytest.raises(ConfigError, match=r"missing .*heads\.new_task"):
        load_weights(target, ckpt, allow_missing_prefixes=("heads.new",))

    # Unexpected key still fails even when allow_missing_prefixes is set.
    bad_unexpected = tmp_path / "unexpected.ckpt"
    torch.save({"state_dict": {**base_state, "model.extra.weight": torch.zeros(1)}}, bad_unexpected)
    with pytest.raises(ConfigError, match=r"unexpected .*extra\.weight"):
        load_weights(target, bad_unexpected, allow_missing_prefixes=("heads.new_task",))

    # Shape mismatch still fails even when allow_missing_prefixes is set.
    bad_shape = tmp_path / "bad_shape.ckpt"
    wrong_shape_state = dict(base_state)
    wrong_shape_state["model.heads.old_task.weight"] = torch.zeros(7, 3)
    torch.save({"state_dict": wrong_shape_state}, bad_shape)
    with pytest.raises(ConfigError, match="incompatible tensor shapes"):
        load_weights(target, bad_shape, allow_missing_prefixes=("heads.new_task",))


def test_load_weights_supports_custom_root_prefix(tmp_path: Path) -> None:
    torch.manual_seed(1)
    source = nn.ModuleDict({"metric": nn.Linear(3, 2, bias=False)})
    ckpt = tmp_path / "tasks.ckpt"
    torch.save({"state_dict": {f"tasks.{k}": v.clone() for k, v in source.state_dict().items()}}, ckpt)

    target = nn.ModuleDict({"metric": nn.Linear(3, 2, bias=False)})
    load_weights(target, ckpt, root_prefix="tasks.")
    torch.testing.assert_close(target.state_dict()["metric.weight"], source.state_dict()["metric.weight"])


def test_load_weights_allow_missing_preserves_raw_state_dict_with_model_submodule(tmp_path: Path) -> None:
    class _NestedModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Linear(4, 3)
            self.heads = nn.ModuleDict({"old_task": nn.Linear(3, 2), "new_task": nn.Linear(3, 4)})

    torch.manual_seed(2)
    base = _NestedModel()
    raw_state = {k: v.clone() for k, v in base.state_dict().items() if not k.startswith("heads.new_task.")}
    ckpt = tmp_path / "raw_nested.ckpt"
    torch.save(raw_state, ckpt)

    target = _NestedModel()
    load_weights(target, ckpt, allow_missing_prefixes=("heads.new_task",))
    torch.testing.assert_close(target.model.weight, base.model.weight)
    torch.testing.assert_close(target.state_dict()["heads.old_task.weight"], base.state_dict()["heads.old_task.weight"])
