"""Prediction heads for named model features."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import ClassVar

import torch
import torch.nn.functional as F  # noqa: N812
from timm.layers import AttentionPool2d, RotAttentionPool2d, SelectAdaptivePool2d, get_act_layer, get_norm_layer
from torch import Tensor, nn

from mlfw.core import ConfigError, Layout, ModelError, TensorInfo
from mlfw.models.registry import head_registry, projection_registry

_ADAPTIVE_POOL_MODES = ("avg", "max", "avgmax", "catavgmax")
_ATTENTION_POOL_MODES = ("attention", "rot_attention")


def _build_pooling(pooling: str, in_features: int) -> tuple[nn.Module, int]:
    if pooling in _ADAPTIVE_POOL_MODES:
        adaptive = SelectAdaptivePool2d(pool_type=pooling, flatten=True)
        return adaptive, in_features * adaptive.feat_mult()
    if pooling in _ATTENTION_POOL_MODES:
        if pooling == "rot_attention" and in_features % 4:
            raise ConfigError(f"rot_attention requires in_features divisible by 4, got {in_features}.")
        pooling_class = AttentionPool2d if pooling == "attention" else RotAttentionPool2d
        return pooling_class(in_features=in_features, out_features=0, num_heads=1), in_features
    choices = ", ".join((*_ADAPTIVE_POOL_MODES, *_ATTENTION_POOL_MODES))
    raise ConfigError(f"Unknown pooling {pooling!r}. Choose one of: {choices}.")


def _normalize_hidden_features(hidden_features: Sequence[int] | int) -> tuple[int, ...]:
    hidden = (hidden_features,) if isinstance(hidden_features, int) else hidden_features
    if not isinstance(hidden, (list, tuple)) or not hidden or any(type(size) is not int or size < 1 for size in hidden):
        raise ConfigError("MLP hidden_features must contain positive integer sizes.")
    return tuple(hidden)


def _resolve_activation(name: str) -> Callable[[], nn.Module]:
    if not isinstance(name, str) or not name:
        raise ConfigError("MLP activation must be a nonempty timm activation name.")
    try:
        activation_factory: Callable[[], nn.Module] = get_act_layer(name)
    except KeyError as exc:
        raise ConfigError(f"Unknown MLP activation {name!r}.") from exc
    return activation_factory


def _build_norm(norm: str, channels: int) -> nn.Module:
    if not isinstance(norm, str) or not norm:
        raise ConfigError("MLP norm must be a nonempty timm normalization name.")
    canonical = norm.replace("_", "").lower()
    if "2d" in canonical or canonical == "batchnorm":
        raise ConfigError(f"MLP norm {norm!r} requires a spatial input; pooling produces [B,C].")
    try:
        norm_class = get_norm_layer(canonical)
        # Preserve the PyTorch LayerNorm epsilon used by existing heads.
        module: nn.Module = norm_class(channels, eps=1e-5) if canonical == "layernorm" else norm_class(channels)
    except (KeyError, ValueError) as exc:
        raise ConfigError(f"Cannot build MLP norm {norm!r} for {channels} channels: {exc}") from exc
    return module


class Head(nn.Module, ABC):
    """Framework extension point for a prediction from one feature tensor."""

    outputs_cosines: ClassVar[bool] = False

    @abstractmethod
    def forward(self, inputs: Tensor) -> Tensor:
        """Map one batch of features to task predictions."""

    def validate_layout(self, feature: TensorInfo | None, output_info: TensorInfo) -> None:
        """Check layout constraints at construction when the source layout is known."""


class PooledHead(Head):
    """Global prediction over a vector or an explicitly pooled feature map."""

    def __init__(self, in_features: int, pooling: str | None) -> None:
        super().__init__()
        self.pooling: nn.Module | None = None
        self.pooled_features = in_features
        if pooling is not None:
            self.pooling, self.pooled_features = _build_pooling(pooling, in_features)

    def validate_layout(self, feature: TensorInfo | None, output_info: TensorInfo) -> None:
        if output_info.layout is not Layout.GLOBAL:
            raise ConfigError(f"{type(self).__name__} produces global logits.")
        if feature is None:
            return
        if feature.layout is Layout.SPATIAL and self.pooling is None:
            raise ConfigError("A spatial input requires pooling (for example, pooling: avg).")
        if feature.layout is Layout.GLOBAL and self.pooling is not None:
            raise ConfigError("A global input is incompatible with pooling.")
        if feature.layout is Layout.TOKENS:
            raise ConfigError(f"{type(self).__name__} does not accept token sequences; use a custom token head.")

    def pool(self, inputs: Tensor) -> Tensor:
        if inputs.ndim == 2 and self.pooling is None:
            return inputs
        if inputs.ndim == 4 and self.pooling is not None:
            pooled: Tensor = self.pooling(inputs)
            return pooled
        raise ModelError(f"Expected [B,C] features or [B,C,H,W] with explicit pooling, got {tuple(inputs.shape)}.")


@projection_registry.register("linear")
@head_registry.register("linear")
class LinearHead(PooledHead):
    """Linear predictor with optional spatial pooling."""

    def __init__(self, in_features: int, out_features: int, pooling: str | None = None, bias: bool = True) -> None:
        super().__init__(in_features, pooling)
        self.out_features = out_features
        self.fc = nn.Linear(self.pooled_features, out_features, bias=bias)

    def forward(self, inputs: Tensor) -> Tensor:
        output: Tensor = self.fc(self.pool(inputs))
        return output


@projection_registry.register("mlp")
@head_registry.register("mlp")
class MLPHead(PooledHead):
    """Multilayer predictor with addressable linear layers fc1, fc2, and so on."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        hidden_features: Sequence[int] | int,
        pooling: str | None = None,
        activation: str = "relu",
        *,
        norm: str | None = None,
        dropout: float = 0.0,
        bias: bool = True,
    ) -> None:
        super().__init__(in_features, pooling)
        hidden = _normalize_hidden_features(hidden_features)
        activation_factory = _resolve_activation(activation)
        if type(dropout) not in (int, float) or not 0 <= dropout <= 1:
            raise ConfigError(f"MLP dropout must be a probability between 0 and 1, got {dropout!r}.")

        self.out_features = out_features
        current_features = self.pooled_features
        step_names: list[str] = []
        if norm is not None:
            self.norm = _build_norm(norm, current_features)
            step_names.append("norm")
        for index, next_features in enumerate(hidden, start=1):
            fully_connected_name = f"fc{index}"
            activation_name = f"activation{index}"
            self.add_module(fully_connected_name, nn.Linear(current_features, next_features, bias=bias))
            self.add_module(activation_name, activation_factory())
            step_names.extend((fully_connected_name, activation_name))
            current_features = next_features
        if dropout > 0:
            self.dropout = nn.Dropout(dropout)
            step_names.append("dropout")
        final_name = f"fc{len(hidden) + 1}"
        self.add_module(final_name, nn.Linear(current_features, out_features, bias=bias))
        step_names.append(final_name)
        self._step_names: tuple[str, ...] = tuple(step_names)

    def forward(self, inputs: Tensor) -> Tensor:
        value = self.pool(inputs)
        for name in self._step_names:
            value = getattr(self, name)(value)
        return value


@head_registry.register("cosine")
class CosineHead(PooledHead):
    """Normalized cosine-similarity classifier head holding class prototypes in the model.

    Args:
        in_features (int): Input feature channel count (injected by pipeline).
        out_features (int): Number of output classes (injected by pipeline).
        embedding_dim (int | None): Optional intermediate bias-free projection dimension.
        pooling (str | None): Optional spatial pooling mode for ``[B, C, H, W]`` features.
    """

    outputs_cosines = True

    def __init__(
        self,
        in_features: int,
        out_features: int,
        embedding_dim: int | None = None,
        pooling: str | None = None,
    ) -> None:
        super().__init__(in_features, pooling)
        if embedding_dim is not None and (type(embedding_dim) is not int or embedding_dim < 1):
            raise ConfigError(f"CosineHead embedding_dim must be a positive integer or None, got {embedding_dim!r}.")
        self.out_features = out_features
        self.embedding_dim = embedding_dim
        dim = self.pooled_features if embedding_dim is None else embedding_dim
        # No bias: a shift moves the origin that angles are measured from.
        self.projection: nn.Module = (
            nn.Identity() if embedding_dim is None else nn.Linear(self.pooled_features, dim, bias=False)
        )
        self.prototypes = nn.Parameter(torch.empty(out_features, dim))
        nn.init.xavier_uniform_(self.prototypes)

    def forward(self, inputs: Tensor) -> Tensor:
        """Return cosine similarities ``(B, out_features)`` in ``[-1, 1]``."""
        projected: Tensor = self.projection(self.pool(inputs))
        # Normalize in float32 because F.normalize's default eps=1e-12 underflows to 0 in fp16.
        cosines = F.normalize(projected.float(), dim=1) @ F.normalize(self.prototypes.float(), dim=-1).T
        return cosines.to(dtype=projected.dtype)


@projection_registry.register("conv")
@head_registry.register("conv")
class ConvHead(Head):
    """Spatial 2D convolutional predictor preserving feature-map resolution."""

    def __init__(self, in_features: int, out_features: int, kernel_size: int = 1, bias: bool = True) -> None:
        super().__init__()
        if type(kernel_size) is not int or kernel_size < 1 or kernel_size % 2 == 0:
            raise ConfigError(f"ConvHead kernel_size must be a positive odd integer, got {kernel_size!r}.")
        self.out_features = out_features
        self.conv = nn.Conv2d(in_features, out_features, kernel_size=kernel_size, padding=kernel_size // 2, bias=bias)

    def validate_layout(self, feature: TensorInfo | None, output_info: TensorInfo) -> None:
        if output_info.layout is not Layout.SPATIAL:
            raise ConfigError(f"{type(self).__name__} produces spatial logits.")
        if feature is not None and feature.layout is not Layout.SPATIAL:
            raise ConfigError(f"{type(self).__name__} requires a spatial feature map, got {feature.layout}.")

    def forward(self, inputs: Tensor) -> Tensor:
        if inputs.ndim != 4:
            raise ModelError(f"{type(self).__name__} expects [B,C,H,W] features, got {tuple(inputs.shape)}.")
        output: Tensor = self.conv(inputs)
        return output
