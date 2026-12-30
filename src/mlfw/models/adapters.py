"""Parameter-efficient model adapters backed by PEFT (LoRA/DoRA, OFT, LoHa, LoKr)."""

from __future__ import annotations

import logging
import math
import re
import sys
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, Literal, cast

import torch
from torch import nn
from torch.nn.modules.batchnorm import _BatchNorm

from mlfw.core import ConfigError
from mlfw.models.registry import adapter_registry

log = logging.getLogger(__name__)

_ADAPTER_NAME = "default"
_VALID_LORA_BIAS_MODES = ("none", "all", "lora_only")
_VALID_OFT_BIAS_MODES = ("none", "all", "oft_only")
_SUPPORTED_TYPES = (nn.Linear, nn.Conv2d, nn.Conv1d, nn.Embedding, nn.MultiheadAttention)


def is_adapter_layer(module: nn.Module) -> bool:
    """Return True when ``module`` is a PEFT tuner wrapper layer without importing PEFT eagerly."""
    if "peft" not in sys.modules:
        return False
    from peft.tuners.tuners_utils import BaseTunerLayer

    return isinstance(module, BaseTunerLayer)


class Adapter(ABC):
    """In-place parameter-efficient adapter attached to a named submodule of a ``Model``."""

    def __init__(self, model: nn.Module, *, module: str = "encoder", train_bn: bool = False) -> None:
        if not isinstance(module, str) or not module.strip():
            raise ConfigError(f"Adapter.module must be a nonblank submodule path, got {module!r}.")
        if not isinstance(train_bn, bool):
            raise ConfigError(f"Adapter.train_bn must be a bool, got {train_bn!r}.")
        path = module.strip()
        try:
            self.target: nn.Module = model.get_submodule(path)
        except AttributeError as exc:
            available = [name for name, _ in model.named_children()]
            raise ConfigError(
                f"Adapter: unknown module path '{path}'. Available top-level modules: {available}.",
            ) from exc
        self.module = path
        self.train_bn = train_bn
        self._merged = False

    @property
    def merged(self) -> bool:
        """Return whether adapter weights have already been merged into the base module."""
        return self._merged

    def trainable_parameters(self) -> tuple[nn.Parameter, ...]:
        """Return the trainable parameters currently inside the adapted submodule."""
        return tuple(param for param in self.target.parameters() if param.requires_grad)

    def validate_mergeable(self) -> None:
        """Raise ``ConfigError`` when the attached adapter cannot be merged for export."""
        if self._merged:
            return

    @abstractmethod
    def merge(self) -> None:
        """Fold adapter deltas into the base module in-place and unload wrapper layers (idempotent)."""


class _PeftAdapter(Adapter):
    """Shared attachment, BatchNorm freezing, logging, and idempotent merge for PEFT tuners."""

    def _attach_peft(
        self,
        *,
        label: str,
        model_cls: type[Any],
        peft_config: Any,
        requested_targets: str | list[str],
        requested_save: list[str] | None,
        summary: str,
    ) -> None:
        module_modes = {name: submodule.training for name, submodule in self.target.named_modules()}
        try:
            self._peft_model: Any = model_cls(self.target, peft_config, _ADAPTER_NAME)
        except (ValueError, NotImplementedError) as exc:
            candidates = _adaptable_leaf_names(self.target)
            raise ConfigError(
                f"{label} on '{self.module}': {exc} Adaptable leaf modules: {candidates}.",
            ) from exc
        self._label = label

        _validate_matched_modules(
            self.target,
            label=label,
            module_path=self.module,
            requested_targets=requested_targets,
            requested_save=requested_save,
        )

        # Preserve pre-existing eval() flags on layers replaced by PEFT wrappers (e.g. dropout in Python API).
        for name, submodule in self.target.named_modules():
            if name in module_modes and not module_modes[name]:
                submodule.eval()

        for name, submodule in self.target.named_modules():
            if _is_original_module_backup(name):
                continue
            if isinstance(submodule, _BatchNorm):
                if self.train_bn:
                    for parameter in submodule.parameters():
                        parameter.requires_grad = True
                else:
                    # Keep running statistics frozen even when bias='all' makes affine bias trainable.
                    submodule.eval()

        trainable_params = self.trainable_parameters()
        trainable_count = sum(param.numel() for param in trainable_params)
        if trainable_count == 0:
            raise ConfigError(f"{label} on '{self.module}' produced no trainable parameters.")

        total_count = sum(param.numel() for param in self.target.parameters())
        log.info(
            "Attached %s to '%s' (%s, train_bn=%s): %d / %d params trainable.",
            label,
            self.module,
            summary,
            self.train_bn,
            trainable_count,
            total_count,
        )

    def merge(self) -> None:
        """Merge adapter deltas into base layers in-place and restore native module types."""
        if self._merged:
            return
        self._peft_model.merge_and_unload()
        self._merged = True
        log.info("Merged %s into '%s'.", self._label, self.module)


@adapter_registry.register("lora")
class LoraAdapter(_PeftAdapter):
    """Attach a PEFT LoRA (or DoRA / rsLoRA) adapter in-place to a model submodule.

    Args:
        model (nn.Module): Root model supplied by the framework.
        target_modules (str | Sequence[str]): Leaf module suffix list (e.g. ``['qkv', 'proj']``)
            or regex string matched against submodule paths inside ``module``.
        module (str): Dotted submodule path relative to ``model`` (defaults to ``'encoder'``).
        r (int): LoRA rank ``>= 1``. Defaults to ``8``.
        alpha (int): LoRA scaling factor ``>= 1`` (forwarded as ``lora_alpha``). Defaults to ``16``.
        dropout (float): LoRA dropout probability in ``[0, 1)``. Defaults to ``0.0``.
        bias (Literal['none', 'all', 'lora_only']): Which biases remain trainable. Defaults to ``'none'``.
        use_rslora (bool): Use rank-stabilized scaling (``alpha / sqrt(r)``). Defaults to ``False``.
        use_dora (bool): Enable Weight-Decomposed Low-Rank Adaptation (DoRA). Defaults to ``False``.
        modules_to_save (Sequence[str] | None): Optional submodule names kept fully trainable.
        train_bn (bool): Leave BatchNorm affine parameters and running stats trainable. Defaults to ``False``.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        target_modules: str | Sequence[str],
        module: str = "encoder",
        r: int = 8,
        alpha: int | float = 16,
        dropout: float = 0.0,
        bias: Literal["none", "all", "lora_only"] = "none",
        use_rslora: bool = False,
        use_dora: bool = False,
        modules_to_save: Sequence[str] | None = None,
        train_bn: bool = False,
    ) -> None:
        super().__init__(model, module=module, train_bn=train_bn)
        normalized_targets = _normalize_target_modules(target_modules, label="LoraAdapter")
        normalized_save = _normalize_modules_to_save(modules_to_save, label="LoraAdapter")
        _validate_positive_int(r, label="LoraAdapter.r")
        _validate_positive_number(alpha, label="LoraAdapter.alpha")
        _validate_probability(dropout, label="LoraAdapter.dropout")
        if bias not in _VALID_LORA_BIAS_MODES:
            raise ConfigError(f"LoraAdapter.bias must be one of {_VALID_LORA_BIAS_MODES}, got {bias!r}.")
        _validate_bool(use_rslora, label="LoraAdapter.use_rslora")
        _validate_bool(use_dora, label="LoraAdapter.use_dora")

        peft = _import_peft()
        peft_config = peft.LoraConfig(
            r=r,
            lora_alpha=cast(int, alpha),
            lora_dropout=float(dropout),
            target_modules=normalized_targets,
            bias=bias,
            use_rslora=use_rslora,
            use_dora=use_dora,
            modules_to_save=normalized_save,
        )
        self._attach_peft(
            label="LoraAdapter",
            model_cls=peft.LoraModel,
            peft_config=peft_config,
            requested_targets=normalized_targets,
            requested_save=normalized_save,
            summary=f"r={r}, alpha={alpha}, dora={use_dora}, rslora={use_rslora}",
        )

    def validate_mergeable(self) -> None:
        """Reject grouped convolutions that PEFT LoRA cannot merge back for export."""
        from peft.tuners.tuners_utils import BaseTunerLayer

        offending = [
            f"{name} (groups={base.groups})"
            for name, submodule in self.target.named_modules()
            if isinstance(submodule, BaseTunerLayer)
            and isinstance(base := submodule.get_base_layer(), (nn.Conv1d, nn.Conv2d, nn.Conv3d))
            and base.groups > 1
        ]
        if offending:
            raise ConfigError(
                f"LoraAdapter on '{self.module}' cannot merge grouped convolution layer(s) for export: "
                f"{offending}. Remove them from target_modules or disable export."
            )


@adapter_registry.register("oft")
class OftAdapter(_PeftAdapter):
    """Attach a PEFT Orthogonal Finetuning (OFT / OFTv2) adapter in-place to a model submodule.

    Args:
        model (nn.Module): Root model supplied by the framework.
        target_modules (str | Sequence[str]): Leaf module suffix list or regex string.
        module (str): Dotted submodule path relative to ``model`` (defaults to ``'encoder'``).
        oft_block_size (int): Block size for block-diagonal orthogonal transform (``0`` if using ``r``).
            Defaults to ``32``.
        r (int): Number of diagonal blocks (``0`` if using ``oft_block_size``). Defaults to ``0``.
        bias (Literal['none', 'all', 'oft_only']): Which biases remain trainable. Defaults to ``'none'``.
        coft (bool): Constrain orthogonal perturbation radius by ``eps``. Defaults to ``False``.
        eps (float): Perturbation bound ``> 0`` when ``coft=True``. Defaults to ``6e-5``.
        block_share (bool): Share parameters across OFT blocks. Defaults to ``False``.
        use_cayley_neumann (bool): Use OFTv2 Cayley-Neumann approximation. Defaults to ``True``.
        modules_to_save (Sequence[str] | None): Optional submodule names kept fully trainable.
        train_bn (bool): Leave BatchNorm affine parameters and running stats trainable. Defaults to ``False``.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        target_modules: str | Sequence[str],
        module: str = "encoder",
        oft_block_size: int = 32,
        r: int = 0,
        bias: Literal["none", "all", "oft_only"] = "none",
        coft: bool = False,
        eps: float = 6e-5,
        block_share: bool = False,
        use_cayley_neumann: bool = True,
        modules_to_save: Sequence[str] | None = None,
        train_bn: bool = False,
    ) -> None:
        super().__init__(model, module=module, train_bn=train_bn)
        normalized_targets = _normalize_target_modules(target_modules, label="OftAdapter")
        normalized_save = _normalize_modules_to_save(modules_to_save, label="OftAdapter")
        _validate_nonnegative_int(oft_block_size, label="OftAdapter.oft_block_size")
        _validate_nonnegative_int(r, label="OftAdapter.r")
        if (oft_block_size > 0) == (r > 0):
            raise ConfigError(
                "OftAdapter: specify either oft_block_size > 0 (with r=0) or r > 0 (with oft_block_size=0), not both."
            )
        if bias not in _VALID_OFT_BIAS_MODES:
            raise ConfigError(f"OftAdapter.bias must be one of {_VALID_OFT_BIAS_MODES}, got {bias!r}.")
        _validate_bool(coft, label="OftAdapter.coft")
        _validate_positive_number(eps, label="OftAdapter.eps")
        _validate_bool(block_share, label="OftAdapter.block_share")
        _validate_bool(use_cayley_neumann, label="OftAdapter.use_cayley_neumann")

        peft = _import_peft()
        peft_config = peft.OFTConfig(
            r=r,
            oft_block_size=oft_block_size,
            target_modules=normalized_targets,
            bias=bias,
            coft=coft,
            eps=float(eps),
            block_share=block_share,
            use_cayley_neumann=use_cayley_neumann,
            modules_to_save=normalized_save,
        )
        self._attach_peft(
            label="OftAdapter",
            model_cls=peft.OFTModel,
            peft_config=peft_config,
            requested_targets=normalized_targets,
            requested_save=normalized_save,
            summary=f"oft_block_size={oft_block_size}, r={r}, coft={coft}, block_share={block_share}",
        )
        # PEFT's OFT Conv2d forward calls orig_weight.view(out_features, -1), which requires contiguous weights.
        for submodule in self.target.modules():
            if is_adapter_layer(submodule):
                get_base = getattr(submodule, "get_base_layer", None)
                base_layer = get_base() if callable(get_base) else None
                if isinstance(base_layer, nn.Conv2d) and not base_layer.weight.is_contiguous():
                    base_layer.to(memory_format=torch.contiguous_format)


@adapter_registry.register("loha")
class LoHaAdapter(_PeftAdapter):
    """Attach a PEFT LoHa (Hadamard product low-rank) adapter in-place to a model submodule.

    Args:
        model (nn.Module): Root model supplied by the framework.
        target_modules (str | Sequence[str]): Leaf module suffix list or regex string.
        module (str): Dotted submodule path relative to ``model`` (defaults to ``'encoder'``).
        r (int): Adapter rank ``>= 1``. Defaults to ``8``.
        alpha (int): Scaling factor ``>= 1``. Defaults to ``8``.
        module_dropout (float): Module dropout probability in ``[0, 1)``. Defaults to ``0.0``.
        use_effective_conv2d (bool): Use effective rank decomposition for Conv2d layers. Defaults to ``False``.
        modules_to_save (Sequence[str] | None): Optional submodule names kept fully trainable.
        train_bn (bool): Leave BatchNorm affine parameters and running stats trainable. Defaults to ``False``.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        target_modules: str | Sequence[str],
        module: str = "encoder",
        r: int = 8,
        alpha: int = 8,
        module_dropout: float = 0.0,
        use_effective_conv2d: bool = False,
        modules_to_save: Sequence[str] | None = None,
        train_bn: bool = False,
    ) -> None:
        super().__init__(model, module=module, train_bn=train_bn)
        normalized_targets = _normalize_target_modules(target_modules, label="LoHaAdapter")
        normalized_save = _normalize_modules_to_save(modules_to_save, label="LoHaAdapter")
        _validate_positive_int(r, label="LoHaAdapter.r")
        _validate_positive_number(alpha, label="LoHaAdapter.alpha")
        _validate_probability(module_dropout, label="LoHaAdapter.module_dropout")
        _validate_bool(use_effective_conv2d, label="LoHaAdapter.use_effective_conv2d")

        peft = _import_peft()
        # Omit rank_dropout: PEFT 0.22.0 divides the mask by drop.mean() without guarding against all-zero masks (NaN).
        peft_config = peft.LoHaConfig(
            r=r,
            alpha=alpha,
            module_dropout=float(module_dropout),
            use_effective_conv2d=use_effective_conv2d,
            target_modules=normalized_targets,
            modules_to_save=normalized_save,
        )
        self._attach_peft(
            label="LoHaAdapter",
            model_cls=peft.LoHaModel,
            peft_config=peft_config,
            requested_targets=normalized_targets,
            requested_save=normalized_save,
            summary=f"r={r}, alpha={alpha}",
        )


@adapter_registry.register("lokr")
class LoKrAdapter(_PeftAdapter):
    """Attach a PEFT LoKr (Kronecker product low-rank) adapter in-place to a model submodule.

    Args:
        model (nn.Module): Root model supplied by the framework.
        target_modules (str | Sequence[str]): Leaf module suffix list or regex string.
        module (str): Dotted submodule path relative to ``model`` (defaults to ``'encoder'``).
        r (int): Adapter rank ``>= 1``. Defaults to ``8``.
        alpha (int): Scaling factor ``>= 1``. Defaults to ``8``.
        module_dropout (float): Module dropout probability in ``[0, 1)``. Defaults to ``0.0``.
        decompose_both (bool): Also factorize the larger Kronecker matrix. Defaults to ``False``.
        decompose_factor (int): Factorization factor (``-1`` for automatic or ``>= 2``). Defaults to ``-1``.
        use_effective_conv2d (bool): Use effective rank decomposition for Conv2d layers. Defaults to ``False``.
        modules_to_save (Sequence[str] | None): Optional submodule names kept fully trainable.
        train_bn (bool): Leave BatchNorm affine parameters and running stats trainable. Defaults to ``False``.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        target_modules: str | Sequence[str],
        module: str = "encoder",
        r: int = 8,
        alpha: int = 8,
        rank_dropout: float = 0.0,
        module_dropout: float = 0.0,
        decompose_both: bool = False,
        decompose_factor: int = -1,
        use_effective_conv2d: bool = False,
        modules_to_save: Sequence[str] | None = None,
        train_bn: bool = False,
    ) -> None:
        super().__init__(model, module=module, train_bn=train_bn)
        normalized_targets = _normalize_target_modules(target_modules, label="LoKrAdapter")
        normalized_save = _normalize_modules_to_save(modules_to_save, label="LoKrAdapter")
        _validate_positive_int(r, label="LoKrAdapter.r")
        _validate_positive_number(alpha, label="LoKrAdapter.alpha")
        _validate_probability(rank_dropout, label="LoKrAdapter.rank_dropout")
        _validate_probability(module_dropout, label="LoKrAdapter.module_dropout")
        _validate_bool(decompose_both, label="LoKrAdapter.decompose_both")
        if (
            isinstance(decompose_factor, bool)
            or not isinstance(decompose_factor, int)
            or (decompose_factor != -1 and decompose_factor < 2)
        ):
            raise ConfigError(f"LoKrAdapter.decompose_factor must be -1 or an integer >= 2, got {decompose_factor!r}.")
        _validate_bool(use_effective_conv2d, label="LoKrAdapter.use_effective_conv2d")

        peft = _import_peft()
        peft_config = peft.LoKrConfig(
            r=r,
            alpha=alpha,
            rank_dropout=float(rank_dropout),
            module_dropout=float(module_dropout),
            decompose_both=decompose_both,
            decompose_factor=decompose_factor,
            use_effective_conv2d=use_effective_conv2d,
            target_modules=normalized_targets,
            modules_to_save=normalized_save,
        )
        self._attach_peft(
            label="LoKrAdapter",
            model_cls=peft.LoKrModel,
            peft_config=peft_config,
            requested_targets=normalized_targets,
            requested_save=normalized_save,
            summary=f"r={r}, alpha={alpha}, decompose_factor={decompose_factor}",
        )


def _import_peft() -> Any:
    try:
        import peft
    except ImportError as exc:
        raise ConfigError(
            "Install the 'peft' extra (e.g. `uv sync --extra peft` or `pip install 'mlfw[peft]'`) "
            "to enable PEFT adapters."
        ) from exc
    return peft


def _is_original_module_backup(name: str) -> bool:
    return name == "original_module" or name.endswith(".original_module") or ".original_module." in name


def _validate_matched_modules(
    root: nn.Module,
    *,
    label: str,
    module_path: str,
    requested_targets: str | list[str],
    requested_save: list[str] | None,
) -> None:
    from peft.tuners.tuners_utils import BaseTunerLayer
    from peft.utils.other import ModulesToSaveWrapper

    if isinstance(requested_targets, list):
        adapted_keys = [name for name, mod in root.named_modules() if isinstance(mod, BaseTunerLayer)]
        unmatched_targets = [
            item
            for item in requested_targets
            if not any(key == item or key.endswith(f".{item}") for key in adapted_keys)
        ]
        if unmatched_targets:
            candidates = _adaptable_leaf_names(root)
            raise ConfigError(
                f"{label} on '{module_path}': target_modules entries {unmatched_targets} matched no adaptable "
                f"modules. Adaptable leaf modules: {candidates}."
            )

    if requested_save is not None:
        saved_keys = [name for name, mod in root.named_modules() if isinstance(mod, ModulesToSaveWrapper)]
        unmatched_save = [
            item for item in requested_save if not any(key == item or key.endswith(f".{item}") for key in saved_keys)
        ]
        if unmatched_save:
            raise ConfigError(
                f"{label} on '{module_path}': modules_to_save entries {unmatched_save} matched no submodules."
            )


def _normalize_target_modules(target_modules: str | Sequence[str], *, label: str) -> str | list[str]:
    if isinstance(target_modules, str):
        cleaned = target_modules.strip()
        if not cleaned:
            raise ConfigError(f"{label}.target_modules cannot be empty or whitespace.")
        try:
            re.compile(cleaned)
        except re.error as exc:
            raise ConfigError(f"{label}.target_modules: invalid regex {cleaned!r}: {exc}") from exc
        return cleaned
    if isinstance(target_modules, (bytes, bytearray)) or not isinstance(target_modules, Sequence):
        raise ConfigError(
            f"{label}.target_modules must be a regex string or sequence of module names, got {target_modules!r}."
        )
    items = [item.strip() if isinstance(item, str) else "" for item in target_modules]
    if not items or any(not item for item in items):
        raise ConfigError(
            f"{label}.target_modules must be a non-empty sequence of nonblank strings, got {target_modules!r}."
        )
    return items


def _normalize_modules_to_save(modules_to_save: Sequence[str] | None, *, label: str) -> list[str] | None:
    if modules_to_save is None:
        return None
    if isinstance(modules_to_save, (str, bytes, bytearray)) or not isinstance(modules_to_save, Sequence):
        raise ConfigError(
            f"{label}.modules_to_save must be a sequence of module names or None, got {modules_to_save!r}."
        )
    items = [item.strip() if isinstance(item, str) else "" for item in modules_to_save]
    if not items or any(not item for item in items):
        raise ConfigError(
            f"{label}.modules_to_save must be a non-empty sequence of nonblank strings, got {modules_to_save!r}."
        )
    return items


def _validate_positive_int(value: int, *, label: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ConfigError(f"{label} must be an integer >= 1, got {value!r}.")


def _validate_nonnegative_int(value: int, *, label: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ConfigError(f"{label} must be an integer >= 0, got {value!r}.")


def _validate_positive_number(value: int | float, *, label: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ConfigError(f"{label} must be a finite number > 0, got {value!r}.")


def _validate_probability(value: float, *, label: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 0.0 <= value < 1.0
    ):
        raise ConfigError(f"{label} must be a finite float in [0, 1), got {value!r}.")


def _validate_bool(value: bool, *, label: str) -> None:
    if not isinstance(value, bool):
        raise ConfigError(f"{label} must be a bool, got {value!r}.")


def _adaptable_leaf_names(root: nn.Module) -> list[str]:
    names = {
        name.rsplit(".", 1)[-1]
        for name, submodule in root.named_modules()
        if name and isinstance(submodule, _SUPPORTED_TYPES)
    }
    return sorted(names)
