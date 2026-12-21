"""Freeze named model submodules permanently or until a target epoch."""

from __future__ import annotations

import logging
from collections.abc import Sequence

import lightning
from lightning.pytorch.callbacks import Callback
from torch import nn
from torch.nn.modules.batchnorm import _BatchNorm
from torch.nn.parallel import DistributedDataParallel

from mlfw.callbacks._schedule import resolve_epoch_threshold, validate_epoch_threshold
from mlfw.callbacks.registry import callback_registry
from mlfw.core import ConfigError, normalize_input_names

log = logging.getLogger(__name__)


@callback_registry.register("freeze")
class Freeze(Callback):
    """Freeze model submodules relative to ``model`` (``until``: epochs or fraction of ``max_epochs``).

    Paths are resolved relative to ``pl_module.model`` when present (falling back to ``pl_module``).
    Only parameters that were trainable before freezing are restored on unfreeze. With ``train_bn=False``
    (default), BatchNorm layers inside frozen submodules stay in ``eval()`` so pretrained running statistics
    are preserved without train/val shift.

    Args:
        modules (str | Sequence[str]): Dotted submodule path(s) relative to the model (e.g. ``'encoder'``
            or ``['encoder', 'decoder']``).
        until (int | float | None): Optional unfreeze schedule: integer ``>= 1`` unfreezes at that 0-based
            epoch (e.g. ``1`` keeps modules frozen during epoch 0 and unfreezes at epoch 1), float in ``(0, 1)``
            unfreezes after that fraction of ``trainer.max_epochs`` (rounded up), ``None`` stays frozen for
            the entire run.
        train_bn (bool): When ``True``, leave BatchNorm layers inside frozen modules trainable. Defaults to ``False``.
    """

    def __init__(
        self,
        modules: str | Sequence[str],
        *,
        until: int | float | None = None,
        train_bn: bool = False,
    ) -> None:
        super().__init__()
        if not isinstance(train_bn, bool):
            raise ConfigError(f"Freeze.train_bn must be a bool, got {train_bn!r}.")
        self.modules = normalize_input_names(modules, field="Freeze.modules")
        self.until = validate_epoch_threshold(until, field="Freeze.until")
        self.train_bn = train_bn
        self._until_epoch: int | None = None
        self._frozen = False
        self._frozen_params: tuple[nn.Parameter, ...] = ()
        self._frozen_bns: tuple[_BatchNorm, ...] = ()

    def resolve_modules(self, root: nn.Module) -> tuple[nn.Module, ...]:
        """Resolve declared submodule paths against ``root`` and fail fast on unknown paths."""
        resolved: list[nn.Module] = []
        for path in self.modules:
            try:
                resolved.append(root.get_submodule(path))
            except AttributeError as exc:
                available = [name for name, _ in root.named_children()]
                raise ConfigError(
                    f"Freeze: unknown module path '{path}'. Available top-level modules: {available}.",
                ) from exc
        return tuple(resolved)

    def _target_root(self, pl_module: lightning.LightningModule) -> nn.Module:
        model = getattr(pl_module, "model", None)
        return model if isinstance(model, nn.Module) else pl_module

    def _freeze_targets(self, targets: tuple[nn.Module, ...]) -> None:
        bn_param_ids: set[int] = set()
        if self.train_bn:
            bn_param_ids = {
                id(parameter)
                for target in targets
                for module in target.modules()
                if isinstance(module, _BatchNorm)
                for parameter in module.parameters()
            }

        frozen_params: list[nn.Parameter] = []
        seen: set[int] = set()
        for target in targets:
            for parameter in target.parameters():
                param_id = id(parameter)
                if param_id in seen or param_id in bn_param_ids or not parameter.requires_grad:
                    continue
                seen.add(param_id)
                parameter.requires_grad = False
                frozen_params.append(parameter)
        self._frozen_params = tuple(frozen_params)

        if self.train_bn:
            self._frozen_bns = ()
            return
        self._frozen_bns = tuple(
            dict.fromkeys(
                module for target in targets for module in target.modules() if isinstance(module, _BatchNorm)
            ),
        )
        self._keep_bn_eval()

    def _unfreeze_targets(self) -> None:
        for parameter in self._frozen_params:
            parameter.requires_grad = True
        for bn in self._frozen_bns:
            bn.train()
        self._frozen_params = ()
        self._frozen_bns = ()
        self._frozen = False

    def _keep_bn_eval(self) -> None:
        for bn in self._frozen_bns:
            if bn.training:
                bn.eval()

    def setup(self, trainer: lightning.Trainer, pl_module: lightning.LightningModule, stage: str) -> None:
        """Apply permanent freezes before DDP wrapping so default DDP ignores frozen parameters."""
        del trainer
        if stage != "fit" or self.until is not None:
            return
        self._freeze_targets(self.resolve_modules(self._target_root(pl_module)))
        self._frozen = True

    def on_fit_start(self, trainer: lightning.Trainer, pl_module: lightning.LightningModule) -> None:
        """Resolve unfreeze epoch, validate DDP compatibility, and apply freeze unless resumed past it."""
        self._until_epoch = resolve_epoch_threshold(self.until, trainer.max_epochs, field="Freeze.until")
        if self._until_epoch is not None and trainer.current_epoch >= self._until_epoch:
            self._frozen = False
            self._frozen_params = ()
            self._frozen_bns = ()
            return
        joined = ", ".join(self.modules)
        if (
            self._until_epoch is not None
            and isinstance(trainer.model, DistributedDataParallel)
            and not trainer.model.find_unused_parameters
        ):
            raise ConfigError(
                f"Temporary Freeze on '{joined}' (until={self.until!r}) under DDP requires unused parameter "
                "detection; set 'training.strategy=ddp_find_unused_parameters_true' or freeze permanently.",
            )
        if not self._frozen:
            self._freeze_targets(self.resolve_modules(self._target_root(pl_module)))
            self._frozen = True
        elif not self.train_bn:
            self._keep_bn_eval()
        if self._until_epoch is None:
            log.info("Frozen %s for full training (train_bn=%s).", joined, self.train_bn)
        else:
            log.info("Frozen %s until epoch %d (train_bn=%s).", joined, self._until_epoch, self.train_bn)

    def on_train_epoch_start(self, trainer: lightning.Trainer, pl_module: lightning.LightningModule) -> None:
        """Unfreeze once the target epoch is reached, or keep frozen BatchNorm layers in eval mode."""
        del pl_module
        if not self._frozen:
            return
        if self._until_epoch is not None and trainer.current_epoch >= self._until_epoch:
            self._unfreeze_targets()
            log.info("Unfrozen %s at epoch %d.", ", ".join(self.modules), trainer.current_epoch)
            return
        if not self.train_bn:
            self._keep_bn_eval()
