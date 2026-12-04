"""Single-input backbone, named prediction heads, and safe ModuleDict construction."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from torch import Tensor, nn

from mlfw.core import BackboneOutput, ConfigError, ModelError, ModelOutput

_RESERVED_MODULE_ATTRS: frozenset[str] = frozenset(dir(nn.Module)) | frozenset(vars(nn.Module()))


def as_module_dict(modules: Mapping[str, nn.Module], *, label: str) -> nn.ModuleDict:
    """Wrap named submodules in `nn.ModuleDict`, refusing names reserved by `nn.Module`."""
    reserved = sorted(name for name in modules if name in _RESERVED_MODULE_ATTRS)
    if reserved:
        raise ConfigError(
            f"Reserved PyTorch nn.Module attribute name(s) {reserved} cannot be used as {label} name(s); rename them.",
        )
    return nn.ModuleDict(modules)


class CompositeModel(nn.Module):
    """Routes one tensor input through a backbone and independent task heads."""

    def __init__(self, backbone: nn.Module, heads: Mapping[str, nn.Module], input_name: str = "image") -> None:
        super().__init__()
        self.backbone = backbone
        self.heads = as_module_dict(heads, label="task")
        self.input_name = input_name

    def extract_features(self, inputs: dict[str, Any]) -> BackboneOutput:
        """Extract a pooled embedding from the selected input."""
        if len(inputs) != 1:
            raise ModelError(f"CompositeModel expects exactly one input, got {sorted(inputs)}.")
        if self.input_name not in inputs:
            raise ModelError(f"CompositeModel input '{self.input_name}' is missing; got {sorted(inputs)}.")
        value = inputs[self.input_name]
        if not isinstance(value, Tensor):
            raise ModelError(f"CompositeModel input '{self.input_name}' must be a Tensor.")

        features = self.backbone(value)
        if not isinstance(features, Tensor) or features.ndim != 2:
            raise ModelError("CompositeModel backbone must return a pooled Tensor with shape [batch, features].")
        return BackboneOutput(embedding=features)

    def forward(self, inputs: dict[str, Any]) -> ModelOutput:
        """Compute task outputs alongside backbone features in a single pass."""
        backbone_output = self.extract_features(inputs)
        features = backbone_output.embedding
        if features is None:
            raise ModelError("CompositeModel feature extraction returned no embedding.")
        outputs = {name: head(features) for name, head in self.heads.items()}
        return ModelOutput(outputs=outputs, features=backbone_output)
