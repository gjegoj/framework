"""Forward-scoped PyTorch hooks for named intermediate activations."""

from collections.abc import Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial
from typing import Any

from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle

from mlfw.core import ConfigError, ModelError

_active: ContextVar[tuple[object, dict[str, Tensor]] | None] = ContextVar("mlfw_feature_hooks", default=None)


class FeatureHooks:
    """Collect forward-hook activations scoped to the current model or head invocation."""

    def __init__(self, module: nn.Module, paths: Mapping[str, str]) -> None:
        resolved = {}
        for alias, path in paths.items():
            if not alias or not path:
                raise ConfigError(f"Feature alias {alias!r} and module path {path!r} must be nonempty.")
            try:
                resolved[alias] = module.get_submodule(path)
            except AttributeError as exc:
                raise ConfigError(
                    f"Feature {alias!r} references unknown module path {path!r} in {type(module).__name__}."
                ) from exc
        self.paths = dict(paths)
        self.handles: list[RemovableHandle] = [
            child.register_forward_hook(partial(self._record, alias)) for alias, child in resolved.items()
        ]

    def _record(self, alias: str, module: nn.Module, args: tuple[Any, ...], output: Any) -> None:
        active = _active.get()
        if active is None or active[0] is not self:
            return
        if alias in active[1]:
            raise ModelError(f"Feature {alias!r} at {self.paths[alias]!r} executed more than once.")
        if not isinstance(output, Tensor):
            raise ModelError(f"Feature {alias!r} at {self.paths[alias]!r} must produce a Tensor.")
        # An in-place operation downstream must not overwrite this activation.
        active[1][alias] = output.clone()

    @contextmanager
    def collect(self) -> Generator[dict[str, Tensor], None, None]:
        values: dict[str, Tensor] = {}
        token = _active.set((self, values))
        try:
            yield values
            if missing := self.paths.keys() - values.keys():
                raise ModelError(f"Feature module(s) did not execute: {sorted(missing)}.")
        finally:
            _active.reset(token)

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()
