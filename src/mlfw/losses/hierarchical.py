"""Marginalized hierarchical loss over a tree of class labels."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from mlfw.core import ConfigError, DataError, normalize_input_names
from mlfw.losses.classification import CrossEntropyLoss, FocalLoss
from mlfw.losses.composite import sum_weighted_components, validate_term_name, validate_term_weight
from mlfw.losses.registry import loss_registry

_INTERNAL_IGNORE_INDEX = -100
_SUPPORTED_CRITERIA = (CrossEntropyLoss, FocalLoss)


def parent_logits(z: Tensor, parent: Tensor, count: int) -> Tensor:
    """Group child logits along the class axis using a nonempty partition."""
    index = parent.view(1, -1, *([1] * (z.ndim - 2))).expand_as(z)
    base = z.new_zeros((z.shape[0], count, *z.shape[2:]))
    shift = base.scatter_reduce(1, index, z.detach(), reduce="amax", include_self=False)
    scaled = (z - shift.gather(1, index)).exp()
    return shift + base.scatter_add(1, index, scaled).log()


@loss_registry.register("hierarchical")
class HierarchicalLoss(nn.Module):
    """Marginalized hierarchical loss applying a configured criterion at each tree cut.

    Leaf logits are grouped bottom-up via exact log-sum-exp transitions so each level receives
    logits of width ``C_level`` and its own aligned target (hard index or aggregated soft mass).
    Short branches keep terminal leaves as singleton groups on deeper cuts, preserving full
    probability partitions across all levels without masking bias.

    Computations run in FP32, matching v3 precision modes (``32-true``, ``bf16-mixed``,
    ``16-mixed``). Calling ``.double()`` on a module with weighted ``CrossEntropyLoss`` buffers
    is not supported.

    Args:
        hierarchy (Mapping[str, Any] | str | Path): Nested taxonomy mapping (dicts of subgroups
            ending in lists of leaf class names) or path to a ``.json`` file with the same shape.
            YAML files are rejected; pass them through ``extends`` and ``vars`` instead.
        levels (Sequence[Mapping[str, nn.Module]]): Ordered list of single-key mappings
            ``{level_name: criterion}`` (``CrossEntropyLoss`` or ``FocalLoss``), from coarsest cut
            to leaf classes. Using a list preserves level order under YAML ``extends`` merging.
            Within each level, class channels (for ``CrossEntropyLoss(weight=...)`` and
            ``FocalLoss(alpha=...)``) are ordered by **first appearance** when traversing
            ``leaf_classes``, not by key order in ``hierarchy``. For example, given
            ``hierarchy={"food": ["greek", "brie"], "drinks": ["water"]}`` and
            ``leaf_classes=["water", "greek", "brie"]``, the coarse level order is
            ``["drinks", "food"]``.
        leaf_classes (Sequence[str]): Ordered leaf class names matching output channel order
            (injected automatically by multiclass tasks from ``target_encoder.classes``).
        weights (Mapping[str, float] | None): Optional per-level nonnegative scalar weights
            (default ``1.0``). At least one level with ``>= 2`` active nodes must have positive weight.
        ignore_index (int): Target class index ignored at every level. Defaults to ``-100``.
    """

    def __init__(
        self,
        hierarchy: Mapping[str, Any] | str | Path,
        levels: Sequence[Mapping[str, nn.Module]],
        leaf_classes: Sequence[str],
        *,
        weights: Mapping[str, float] | None = None,
        ignore_index: int = _INTERNAL_IGNORE_INDEX,
    ) -> None:
        super().__init__()
        if isinstance(ignore_index, bool) or not isinstance(ignore_index, int):
            raise ConfigError(f"HierarchicalLoss: ignore_index must be an int, got {ignore_index!r}.")
        if isinstance(leaf_classes, (str, bytes, bytearray)) or not isinstance(leaf_classes, Sequence):
            raise ConfigError(
                f"HierarchicalLoss: leaf_classes must be an ordered sequence of strings, "
                f"got {type(leaf_classes).__name__}."
            )
        normalized_classes = normalize_input_names(leaf_classes, field="HierarchicalLoss.leaf_classes")
        if len(normalized_classes) < 2:
            raise ConfigError(
                f"HierarchicalLoss: leaf_classes requires at least 2 classes, got {len(normalized_classes)}."
            )

        tree = _load_hierarchy(hierarchy)
        active_set = set(normalized_classes)
        active_paths, max_depth = _flatten_hierarchy(tree, active_set)
        missing = [name for name in normalized_classes if name not in active_paths]
        if missing:
            raise ConfigError(f"HierarchicalLoss: leaf_classes missing from hierarchy: {missing}.")

        level_counts, parent_tables = _build_transitions(normalized_classes, active_paths, max_depth)
        level_modules, resolved_weights = _parse_levels(
            levels,
            weights,
            level_counts=level_counts,
        )

        for depth, table in parent_tables:
            self.register_buffer(f"_parent_{depth}", torch.tensor(table, dtype=torch.long), persistent=False)

        self.leaf_classes: tuple[str, ...] = normalized_classes
        self.ignore_index: int = ignore_index
        self.level_names: tuple[str, ...] = tuple(level_modules)
        self.levels = nn.ModuleDict(level_modules)
        self.weights: dict[str, float] = resolved_weights
        self._level_counts: tuple[int, ...] = level_counts

    def forward(self, outputs: Tensor, targets: Tensor) -> Tensor:
        """Compute the weighted sum of per-level hierarchical losses."""
        return self.forward_with_components(outputs, targets)[0]

    def forward_with_components(self, outputs: Tensor, targets: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        """Compute weighted total loss and detached unweighted ``loss_<level>`` component logs."""
        self._validate_inputs(outputs, targets)
        return sum_weighted_components(
            self._iter_level_values(outputs, targets),
            context="HierarchicalLoss",
        )

    def _iter_level_values(self, outputs: Tensor, targets: Tensor) -> Iterator[tuple[str, Tensor, float]]:
        z = outputs.float()
        # Shift once in FP32 so large constant logits do not lose log-sum-exp partition offsets.
        z = z - z.detach().amax(dim=1, keepdim=True)
        is_soft = targets.is_floating_point()

        if is_soft:
            soft_targets = targets.float()
            valid: Tensor | None = None
            safe_targets: Tensor | None = None
        else:
            # Cast before comparing so unsigned targets (e.g. uint8 156) cannot alias negative ignore_index (-100).
            indices = targets.long()
            valid = indices != self.ignore_index
            safe_targets = torch.where(valid, indices, 0)
            soft_targets = None

        num_levels = len(self.level_names)
        for idx in range(num_levels - 1, -1, -1):
            name = self.level_names[idx]
            criterion = self.levels[name]
            if is_soft:
                assert soft_targets is not None
                value: Tensor = criterion(z, soft_targets)
            else:
                assert valid is not None and safe_targets is not None
                value = criterion(z, safe_targets.masked_fill(~valid, _INTERNAL_IGNORE_INDEX))
            yield name, value, self.weights[name]

            if idx > 0:
                parent = self.get_buffer(f"_parent_{idx}")
                count = self._level_counts[idx - 1]
                z = parent_logits(z, parent, count)
                if is_soft:
                    assert soft_targets is not None
                    soft_targets = _aggregate_soft_targets(soft_targets, parent, count)
                else:
                    assert safe_targets is not None
                    # index_select rejects negative indices instead of wrapping around from the end.
                    safe_targets = parent.index_select(0, safe_targets.reshape(-1)).view_as(safe_targets)

    def _validate_inputs(self, outputs: Tensor, targets: Tensor) -> None:
        if not outputs.is_floating_point():
            raise DataError(f"HierarchicalLoss: outputs must be floating-point, got {outputs.dtype}.")
        num_classes = len(self.leaf_classes)
        if outputs.ndim < 2 or outputs.shape[1] != num_classes:
            raise DataError(
                f"HierarchicalLoss: expected outputs with shape (B, {num_classes}, ...), got {tuple(outputs.shape)}."
            )
        if targets.is_floating_point():
            if targets.shape != outputs.shape:
                raise DataError(
                    f"HierarchicalLoss: soft targets shape {tuple(targets.shape)} "
                    f"must match outputs shape {tuple(outputs.shape)}."
                )
            return
        if targets.dtype == torch.bool or targets.is_complex():
            raise DataError(f"HierarchicalLoss: hard targets must be integers, got {targets.dtype}.")
        expected_shape = (outputs.shape[0], *outputs.shape[2:])
        if targets.shape != expected_shape:
            raise DataError(
                f"HierarchicalLoss: hard targets shape {tuple(targets.shape)} "
                f"must match expected shape {expected_shape}."
            )


def _aggregate_soft_targets(soft_targets: Tensor, parent: Tensor, count: int) -> Tensor:
    index = parent.view(1, -1, *([1] * (soft_targets.ndim - 2))).expand_as(soft_targets)
    base = soft_targets.new_zeros((soft_targets.shape[0], count, *soft_targets.shape[2:]))
    return base.scatter_add(1, index, soft_targets)


def _load_hierarchy(hierarchy: Mapping[str, Any] | str | Path) -> Mapping[str, Any]:
    if isinstance(hierarchy, (str, Path)):
        path = Path(hierarchy)
        if path.suffix.lower() in {".yaml", ".yml"}:
            raise ConfigError(
                f"HierarchicalLoss: unsupported hierarchy file '{hierarchy}'. "
                "Use a .json file or provide a YAML hierarchy via extends and vars."
            )
        try:
            raw_text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ConfigError(f"HierarchicalLoss: failed to read hierarchy file '{hierarchy}': {exc}") from exc
        try:
            loaded = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise ConfigError(f"HierarchicalLoss: invalid JSON in hierarchy file '{hierarchy}': {exc}") from exc
        if not isinstance(loaded, Mapping) or not loaded:
            raise ConfigError(f"HierarchicalLoss: hierarchy file '{hierarchy}' must contain a non-empty JSON object.")
        return loaded

    if isinstance(hierarchy, Mapping):
        if not hierarchy:
            raise ConfigError("HierarchicalLoss: hierarchy mapping cannot be empty.")
        return hierarchy

    raise ConfigError(
        f"HierarchicalLoss: hierarchy must be a mapping or .json file path, got {type(hierarchy).__name__}."
    )


def _flatten_hierarchy(
    tree: Mapping[str, Any],
    active_set: set[str],
) -> tuple[dict[str, tuple[str, ...]], int]:
    active_paths: dict[str, tuple[str, ...]] = {}
    max_depth = 0

    def _visit(node: Mapping[str, Any], prefix: tuple[str, ...]) -> None:
        nonlocal max_depth
        if not node:
            location = "/".join(prefix) or "<root>"
            raise ConfigError(f"HierarchicalLoss: hierarchy node '{location}' cannot be empty.")
        for raw_key, value in node.items():
            if not isinstance(raw_key, str) or not raw_key.strip():
                location = "/".join(prefix) or "<root>"
                raise ConfigError(f"HierarchicalLoss: invalid hierarchy key {raw_key!r} under '{location}'.")
            branch = (*prefix, raw_key)
            branch_str = "/".join(branch)
            if isinstance(value, Mapping):
                _visit(value, branch)
            elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
                if not value:
                    raise ConfigError(f"HierarchicalLoss: leaf list at '{branch_str}' cannot be empty.")
                depth = len(branch) + 1
                max_depth = max(max_depth, depth)
                for leaf in value:
                    if not isinstance(leaf, str) or not leaf.strip():
                        raise ConfigError(f"HierarchicalLoss: invalid leaf class {leaf!r} at '{branch_str}'.")
                    if leaf in active_set:
                        if leaf in active_paths:
                            existing = "/".join(active_paths[leaf])
                            raise ConfigError(
                                f"HierarchicalLoss: duplicate leaf class '{leaf}' at '{existing}' and '{branch_str}'."
                            )
                        active_paths[leaf] = branch
            else:
                raise ConfigError(
                    f"HierarchicalLoss: hierarchy node '{branch_str}' must map to a subgroup dict or "
                    f"list of leaf strings, got {type(value).__name__}."
                )

    _visit(tree, ())
    return active_paths, max_depth


def _parse_levels(
    levels: Sequence[Mapping[str, nn.Module]],
    weights: Mapping[str, float] | None,
    *,
    level_counts: tuple[int, ...],
) -> tuple[dict[str, nn.Module], dict[str, float]]:
    if isinstance(levels, (str, bytes, bytearray, Mapping)) or not isinstance(levels, Sequence):
        raise ConfigError(
            f"HierarchicalLoss: levels must be an ordered sequence of single-key mappings, got {type(levels).__name__}."
        )
    expected_depth = len(level_counts)
    if len(levels) != expected_depth:
        raise ConfigError(
            f"HierarchicalLoss: expected {expected_depth} levels to match hierarchy depth, got {len(levels)}."
        )
    if weights is not None and not isinstance(weights, Mapping):
        raise ConfigError(f"HierarchicalLoss: weights must be a mapping or None, got {type(weights).__name__}.")

    level_modules: dict[str, nn.Module] = {}
    for index, entry in enumerate(levels):
        if not isinstance(entry, Mapping) or len(entry) != 1:
            detail = f"keys {list(entry)!r}" if isinstance(entry, Mapping) else type(entry).__name__
            raise ConfigError(f"HierarchicalLoss: levels[{index}] must be a single-key mapping, got {detail}.")
        name, criterion = next(iter(entry.items()))
        if not isinstance(name, str) or not name.strip() or any(ch.isspace() for ch in name) or "/" in name:
            raise ConfigError(f"HierarchicalLoss: invalid level name {name!r} at levels[{index}].")
        validate_term_name(name, context="HierarchicalLoss")
        if name in level_modules:
            raise ConfigError(f"HierarchicalLoss: duplicate level name {name!r} at levels[{index}].")

        if type(criterion) not in _SUPPORTED_CRITERIA:
            raise ConfigError(
                f"HierarchicalLoss: level '{name}' must use CrossEntropyLoss or FocalLoss, "
                f"got {type(criterion).__name__}."
            )
        if type(criterion.ignore_index) is not int or criterion.ignore_index != _INTERNAL_IGNORE_INDEX:
            raise ConfigError(
                f"HierarchicalLoss: level '{name}' criterion must keep ignore_index={_INTERNAL_IGNORE_INDEX}, "
                f"got {criterion.ignore_index!r}."
            )
        _validate_level_criterion(name, criterion, num_nodes=level_counts[index])
        level_modules[name] = criterion

    raw_weights = dict(weights or {})
    unknown_weights = sorted(set(raw_weights) - set(level_modules))
    if unknown_weights:
        raise ConfigError(f"HierarchicalLoss: weights given for unknown level(s) {unknown_weights}.")
    resolved_weights = {
        name: validate_term_weight(name, raw_weights.get(name, 1.0), context="HierarchicalLoss")
        for name in level_modules
    }
    if not any(
        resolved_weights[name] > 0.0 and count >= 2 for name, count in zip(level_modules, level_counts, strict=True)
    ):
        raise ConfigError(
            "HierarchicalLoss requires at least one level with positive weight and at least 2 active nodes."
        )
    return level_modules, resolved_weights


def _build_transitions(
    leaf_classes: tuple[str, ...],
    active_paths: Mapping[str, tuple[str, ...]],
    num_levels: int,
) -> tuple[tuple[int, ...], list[tuple[int, list[int]]]]:
    counts = [0] * num_levels
    counts[num_levels - 1] = len(leaf_classes)
    level_reps = list(range(len(leaf_classes)))
    parent_tables: list[tuple[int, list[int]]] = []

    for depth in range(num_levels - 1, 0, -1):
        key_to_id: dict[tuple[str, ...] | int, int] = {}
        parent_ids: list[int] = []
        next_reps: list[int] = []
        for leaf_idx in level_reps:
            ancestors = active_paths[leaf_classes[leaf_idx]]
            key: tuple[str, ...] | int = ancestors[:depth] if len(ancestors) >= depth else leaf_idx
            node_id = key_to_id.get(key)
            if node_id is None:
                node_id = len(next_reps)
                key_to_id[key] = node_id
                next_reps.append(leaf_idx)
            parent_ids.append(node_id)
        parent_tables.append((depth, parent_ids))
        counts[depth - 1] = len(next_reps)
        level_reps = next_reps

    return tuple(counts), parent_tables


def _validate_level_criterion(name: str, criterion: nn.Module, *, num_nodes: int) -> None:
    if isinstance(criterion, CrossEntropyLoss):
        if criterion.reduction != "mean":
            raise ConfigError(
                f"HierarchicalLoss: level '{name}' CrossEntropyLoss requires reduction='mean', "
                f"got {criterion.reduction!r}."
            )
        if criterion.weight is not None and criterion.weight.shape != (num_nodes,):
            raise ConfigError(
                f"HierarchicalLoss: level '{name}' CrossEntropyLoss weight shape must be ({num_nodes},), "
                f"got {tuple(criterion.weight.shape)}."
            )
        return

    assert isinstance(criterion, FocalLoss)
    if criterion.mode != "multiclass":
        raise ConfigError(
            f"HierarchicalLoss: level '{name}' FocalLoss requires mode='multiclass', got {criterion.mode!r}."
        )
    if num_nodes < 2:
        raise ConfigError(f"HierarchicalLoss: level '{name}' FocalLoss requires at least 2 nodes, got {num_nodes}.")
    if criterion.alpha is not None and criterion.alpha.shape != (num_nodes,):
        raise ConfigError(
            f"HierarchicalLoss: level '{name}' FocalLoss alpha shape must be ({num_nodes},), "
            f"got {tuple(criterion.alpha.shape)}."
        )
