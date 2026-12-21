"""Rich model summary displaying module paths as a readable tree."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, override

import lightning
from lightning.pytorch.callbacks import RichModelSummary

from mlfw.callbacks.registry import callback_registry
from mlfw.core import ConfigError

_BRANCH = "├─ "
_LAST = "└─ "
_THROUGH = "│  "
_PAST = "   "
_DEFAULT_HEADER_STYLE = "bold #61afef"
_SIZE_COLUMNS = frozenset({"In sizes", "Out sizes"})


def tree_names(paths: list[str]) -> list[str]:
    """Format ordered dotted module paths as tree-connected leaf names while preserving row order.

    Args:
        paths (list[str]): Ordered dotted module paths (e.g. ``["model", "model.encoder", "model.heads"]``).

    Returns:
        list[str]: Formatted tree labels aligned with the original ``paths`` row indices.
    """
    children: dict[str | None, list[str]] = defaultdict(list)
    for path in paths:
        parent = path.rsplit(".", 1)[0] if "." in path else None
        children[parent].append(path)

    rendered: dict[str, str] = {}

    def _descend(parent: str | None, prefix: str) -> None:
        siblings = children.get(parent, [])
        for index, path in enumerate(siblings):
            is_last = index == len(siblings) - 1
            leaf = path.rsplit(".", 1)[-1]
            rendered[path] = leaf if parent is None else f"{prefix}{_LAST if is_last else _BRANCH}{leaf}"
            child_prefix = prefix if parent is None else prefix + (_PAST if is_last else _THROUGH)
            _descend(path, child_prefix)

    _descend(None, "")
    return [rendered[path] for path in paths]


def format_summary_data(
    summary_data: list[tuple[str, list[str]]],
    *,
    show_sizes: bool = True,
) -> list[tuple[str, list[str]]]:
    """Hide private root subtrees (e.g. ``_metric_modules``) and render ``Name`` as a tree."""
    names = next((values for header, values in summary_data if header == "Name"), None)
    if names is None:
        return summary_data
    keep = [index for index, path in enumerate(names) if not path.startswith("_")]
    formatted: list[tuple[str, list[str]]] = []
    for header, values in summary_data:
        if not show_sizes and header in _SIZE_COLUMNS:
            continue
        if header == " ":
            formatted.append((header, [str(idx) for idx in range(len(keep))]))
        elif header == "Name":
            formatted.append((header, tree_names([values[index] for index in keep])))
        else:
            formatted.append((header, [values[index] for index in keep]))
    return formatted


@callback_registry.register("model_summary")
class TreeModelSummary(RichModelSummary):
    """Lightning ``RichModelSummary`` with tree-formatted module names, FLOPs profiling, and hidden internal modules.

    Args:
        max_depth (int): Maximum nesting depth to display (``-1`` for full depth, ``0`` to disable).
            Defaults to ``3``, exposing ``model`` branches, heads, and top-level encoder stages.
        show_sizes (bool): Show ``In sizes`` and ``Out sizes`` columns when example inputs are available.
            Defaults to ``False``.
        header_style (str): Rich style applied to table headers. Defaults to ``"bold #61afef"``.
        **summarize_kwargs (Any): Extra keyword arguments forwarded to ``RichModelSummary.summarize``.
    """

    def __init__(
        self,
        max_depth: int = 3,
        *,
        show_sizes: bool = False,
        header_style: str = _DEFAULT_HEADER_STYLE,
        **summarize_kwargs: Any,
    ) -> None:
        if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < -1:
            raise ConfigError(f"TreeModelSummary.max_depth must be an integer >= -1, got {max_depth!r}.")
        if not isinstance(show_sizes, bool):
            raise ConfigError(f"TreeModelSummary.show_sizes must be a bool, got {show_sizes!r}.")
        super().__init__(max_depth=max_depth, show_sizes=show_sizes, header_style=header_style, **summarize_kwargs)

    @override
    def on_fit_start(self, trainer: lightning.Trainer, pl_module: lightning.LightningModule) -> None:
        """Supply a temporary example input from the datamodule so Lightning profiles FLOPs and tensor shapes."""
        if not trainer.is_global_zero:
            return
        if pl_module.example_input_array is not None:
            super().on_fit_start(trainer, pl_module)
            return
        datamodule = getattr(trainer, "datamodule", None)
        get_example = getattr(datamodule, "example_inputs", None)
        if not callable(get_example):
            super().on_fit_start(trainer, pl_module)
            return
        pl_module.example_input_array = (get_example(),)
        try:
            super().on_fit_start(trainer, pl_module)
        finally:
            pl_module.example_input_array = None

    @staticmethod
    @override
    def summarize(
        summary_data: list[tuple[str, list[str]]],
        total_parameters: int,
        trainable_parameters: int,
        model_size: float,
        total_training_modes: dict[str, int],
        total_flops: int,
        **summarize_kwargs: Any,
    ) -> None:
        """Render the filtered tree summary via ``RichModelSummary.summarize``."""
        show_sizes = bool(summarize_kwargs.pop("show_sizes", False))
        summarize_kwargs.setdefault("header_style", _DEFAULT_HEADER_STYLE)
        RichModelSummary.summarize(
            format_summary_data(summary_data, show_sizes=show_sizes),
            total_parameters,
            trainable_parameters,
            model_size,
            total_training_modes,
            total_flops,
            **summarize_kwargs,
        )
