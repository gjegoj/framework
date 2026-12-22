"""Tensor-in, tensor-out wrapper stripping framework containers for graph export."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from torch import Tensor, nn

from mlfw.core import ConfigError, ExportError
from mlfw.models import ImageModel, Model


class DeployableModel(nn.Module):
    """Wrap a trained ``Model`` into a pure positional ``(*tensors) -> Tensor | tuple[Tensor, ...]`` graph.

    Only the selected heads are executed during ``forward``. Any postprocessing modules are
    registered inside ``self.postprocessors`` so ``eval()`` and ``to(device)`` apply uniformly.

    Args:
        model (Model): Assembled framework model whose heads contain every output name.
        input_names (Sequence[str]): Ordered model input keys matching positional ``forward`` tensors.
        outputs (Sequence[str] | Mapping[str, nn.Module | None]): Ordered head names, optionally mapped
            to ``nn.Module`` postprocessors (or ``None`` for raw head outputs).
    """

    def __init__(
        self,
        model: Model,
        input_names: Sequence[str],
        outputs: Sequence[str] | Mapping[str, nn.Module | None],
    ) -> None:
        super().__init__()
        names = tuple(input_names)
        if not names or len(set(names)) != len(names):
            raise ConfigError("DeployableModel requires at least one unique input name.")
        if isinstance(model, ImageModel) and len(names) != 1:
            raise ConfigError(
                f"DeployableModel expects exactly 1 input name for ImageModel '{type(model).__name__}', "
                f"got {list(names)}.",
            )

        if isinstance(outputs, Mapping):
            pairs: list[tuple[str, nn.Module | None]] = []
            for name, post in outputs.items():
                if not isinstance(name, str):
                    raise ConfigError(f"DeployableModel output name must be a string, got {type(name).__name__}.")
                if post is not None and not isinstance(post, nn.Module):
                    raise ConfigError(
                        f"DeployableModel postprocessor for '{name}' must be an nn.Module or None, "
                        f"got {type(post).__name__}.",
                    )
                pairs.append((name, post))
        else:
            pairs = []
            seen: set[str] = set()
            for name in outputs:
                if name in seen:
                    raise ConfigError(f"DeployableModel received duplicate output '{name}'.")
                seen.add(name)
                pairs.append((name, None))

        if not pairs:
            raise ConfigError("DeployableModel requires at least one output.")
        for name, _ in pairs:
            if name not in model.heads:
                available = sorted(model.heads.keys())
                raise ConfigError(
                    f"DeployableModel output '{name}' is not in model.heads (available: {available}).",
                )

        self.model = model
        self.input_names: tuple[str, ...] = names
        self.output_names: tuple[str, ...] = tuple(name for name, _ in pairs)
        self.postprocessors = nn.ModuleDict({name: post for name, post in pairs if post is not None})

    def forward(self, *tensors: Tensor) -> Tensor | tuple[Tensor, ...]:
        """Run selected model heads with positional tensors and apply registered postprocessors."""
        if len(tensors) != len(self.input_names):
            expected = ", ".join(self.input_names)
            raise ExportError(
                f"DeployableModel expects {len(self.input_names)} input tensor(s) ({expected}), got {len(tensors)}.",
            )
        if isinstance(self.model, ImageModel):
            raw_outputs = self.model.forward_images(tensors[0], heads=self.output_names)
        else:
            inputs = dict(zip(self.input_names, tensors, strict=True))
            raw_outputs = self.model.forward_heads(inputs, self.output_names)
        results: list[Tensor] = []
        for name in self.output_names:
            tensor = raw_outputs[name]
            if name in self.postprocessors:
                tensor = self.postprocessors[name](tensor)
            if not isinstance(tensor, Tensor):
                raise ExportError(
                    f"Export postprocessing for '{name}' must return a Tensor, got {type(tensor).__name__}.",
                )
            results.append(tensor)
        return results[0] if len(results) == 1 else tuple(results)


def as_outputs(value: Tensor | tuple[Tensor, ...]) -> tuple[Tensor, ...]:
    """Normalize a single-task ``Tensor`` or multi-task ``tuple[Tensor, ...]`` to a tuple."""
    return value if isinstance(value, tuple) else (value,)
