"""Single-input backbone and named prediction heads."""

from collections.abc import Mapping
from typing import Any

from torch import Tensor, nn

from mlfw.core import BackboneOutput, ConfigError


class CompositeModel(nn.Module):
    """Routes one tensor input through a backbone and independent task heads."""

    def __init__(self, backbone: nn.Module, heads: Mapping[str, nn.Module], input_name: str = "image") -> None:
        super().__init__()
        self.backbone = backbone
        self.heads = nn.ModuleDict(heads)
        self.input_name = input_name

    def extract_features(self, inputs: dict[str, Any]) -> BackboneOutput:
        """Extract a pooled embedding from the selected input."""
        if len(inputs) != 1:
            raise ConfigError(f"CompositeModel expects exactly one input, got {sorted(inputs)}.")
        if self.input_name not in inputs:
            raise ConfigError(f"CompositeModel input '{self.input_name}' is missing; got {sorted(inputs)}.")
        value = inputs[self.input_name]
        if not isinstance(value, Tensor):
            raise ConfigError(f"CompositeModel input '{self.input_name}' must be a Tensor.")

        features = self.backbone(value)
        if not isinstance(features, Tensor) or features.ndim != 2:
            raise ConfigError("CompositeModel backbone must return a pooled Tensor with shape [batch, features].")
        return BackboneOutput(embedding=features)

    def forward(self, inputs: dict[str, Any]) -> dict[str, Tensor]:
        """Compute logits for every configured task."""
        features = self.extract_features(inputs).embedding
        if features is None:
            raise RuntimeError("CompositeModel feature extraction returned no embedding.")
        return {name: head(features) for name, head in self.heads.items()}
