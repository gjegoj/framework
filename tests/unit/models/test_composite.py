"""Tests for the single-input composite model."""

import pytest
import torch
from torch import nn

from mlfw.core import BackboneOutput, ConfigError, Model, ModelError, ModelOutput
from mlfw.models import CompositeModel


class _TinyBackbone(nn.Module):
    num_features = 4

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs.flatten(start_dim=1)


class _InvalidBackbone(nn.Module):
    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor]:
        return (inputs,)


def test_composite_model_routes_one_input_through_independent_heads() -> None:
    model = CompositeModel(
        _TinyBackbone(),
        heads={"breed": nn.Linear(4, 3), "age": nn.Linear(4, 1)},
        input_name="photo",
    )

    features = model.extract_features({"photo": torch.arange(8, dtype=torch.float32).reshape(2, 1, 2, 2)})
    result = model({"photo": torch.arange(8, dtype=torch.float32).reshape(2, 1, 2, 2)})

    assert isinstance(model, Model)
    assert isinstance(features, BackboneOutput)
    assert isinstance(result, ModelOutput)
    assert result.features.embedding is not None
    assert result.features.embedding.shape == (2, 4)
    assert features.embedding is not None
    assert torch.equal(result.features.embedding, features.embedding)
    assert features.feature_maps is None
    assert set(result.outputs) == {"breed", "age"}
    assert result.outputs["breed"].shape == (2, 3)
    assert result.outputs["age"].shape == (2, 1)
    assert model.heads["breed"] is not model.heads["age"]


def test_composite_model_refuses_ambiguous_or_invalid_inputs() -> None:
    model = CompositeModel(_TinyBackbone(), {"y": nn.Linear(4, 2)})

    with pytest.raises(ModelError, match="exactly one input"):
        model({"image": torch.zeros(1, 1, 2, 2), "mask": torch.zeros(1, 1, 2, 2)})
    with pytest.raises(ModelError, match="input 'image'"):
        model({"other": torch.zeros(1, 1, 2, 2)})
    with pytest.raises(ModelError, match="must be a Tensor"):
        model({"image": [[0.0]]})


def test_composite_model_refuses_unpooled_backbone_output() -> None:
    model = CompositeModel(_InvalidBackbone(), {"y": nn.Linear(4, 2)})

    with pytest.raises(ModelError, match="pooled Tensor"):
        model.extract_features({"image": torch.zeros(1, 1, 2, 2)})


@pytest.mark.parametrize("bad_name", ["type", "eval", "train", "modules", "to"])
def test_composite_model_rejects_reserved_torch_module_head_names(bad_name: str) -> None:
    with pytest.raises(ConfigError, match=bad_name):
        CompositeModel(_TinyBackbone(), {bad_name: nn.Linear(4, 2)})
