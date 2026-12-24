"""Unit tests for the Freeze callback."""

from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import lightning
import pytest
import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, TensorDataset

from mlfw.callbacks import Freeze
from mlfw.core import ConfigError


class _ToyNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.BatchNorm2d(4))
        self.head = nn.Linear(4, 2)


class _ToyModule(lightning.LightningModule):
    def __init__(self) -> None:
        super().__init__()
        self.model = _ToyNet()
        self.bn_tracked_by_epoch: dict[int, int] = {}

    def training_step(self, batch: tuple[torch.Tensor], batch_idx: int) -> torch.Tensor:
        del batch_idx
        features = self.model.encoder(batch[0]).mean(dim=(-2, -1))
        loss: torch.Tensor = self.model.head(features).pow(2).mean()
        return loss

    def validation_step(self, batch: tuple[torch.Tensor], batch_idx: int) -> None:
        del batch_idx
        _ = self.model.encoder(batch[0])

    def on_train_epoch_end(self) -> None:
        bn = cast(nn.BatchNorm2d, self.model.encoder[1])
        assert bn.num_batches_tracked is not None
        self.bn_tracked_by_epoch[self.current_epoch] = int(bn.num_batches_tracked.item())

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.SGD(self.parameters(), lr=0.1)


class _StubDDP(DistributedDataParallel):
    """Minimal DistributedDataParallel subclass avoiding process-group setup in unit tests."""

    def __init__(self, *, find_unused_parameters: bool) -> None:
        nn.Module.__init__(self)
        self.find_unused_parameters = find_unused_parameters


def test_freeze_validates_constructor_arguments() -> None:
    cb = Freeze("encoder", until=1)
    assert cb.modules == ("encoder",)
    assert cb.until == 1
    assert cb.train_bn is False

    cb_seq = Freeze(["encoder", "head"], until=0.5, train_bn=True)
    assert cb_seq.modules == ("encoder", "head")
    assert cb_seq.until == 0.5
    assert cb_seq.train_bn is True

    for bad_modules in ("", "  ", [], ["encoder", "encoder"], [123]):
        with pytest.raises(ConfigError, match=r"Freeze\.modules"):
            Freeze(bad_modules)  # type: ignore[arg-type]

    for bad_until in (0, -1, 0.0, -0.2, 1.0, 1.5, float("nan"), float("inf"), True, False, "2"):
        with pytest.raises(ConfigError, match=r"Freeze\.until"):
            Freeze("encoder", until=bad_until)  # type: ignore[arg-type]

    with pytest.raises(ConfigError, match=r"Freeze\.train_bn"):
        Freeze("encoder", train_bn="false")  # type: ignore[arg-type]


def test_freeze_resolve_targets_supports_nested_modules_and_parameters() -> None:
    net = _ToyNet()
    cb = Freeze(["encoder.0", "head"])
    assert cb.resolve_targets(net) == (net.encoder[0], net.head)

    class _TokenEncoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cls_token = nn.Parameter(torch.zeros(1, 1, 4))
            self.reg_token = nn.Parameter(torch.zeros(1, 2, 4))
            self.register_buffer("scale", torch.ones(1))
            self.block = nn.Linear(4, 4)

    class _TokenModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = _TokenEncoder()

    token_model = _TokenModel()
    resolved = Freeze(["encoder.cls_token", "encoder.reg_token", "encoder.block"]).resolve_targets(token_model)
    assert resolved == (token_model.encoder.cls_token, token_model.encoder.reg_token, token_model.encoder.block)

    with pytest.raises(ConfigError, match=r"unknown module or parameter path 'encoder\.scale'"):
        Freeze("encoder.scale").resolve_targets(token_model)

    with pytest.raises(ConfigError, match=r"unknown module or parameter path 'missing'.*\['encoder', 'head'\]"):
        Freeze("missing").resolve_targets(net)


def test_freeze_train_bn_false_keeps_bn_eval_across_mid_epoch_validation_and_restores_on_unfreeze() -> None:
    module = _ToyModule()
    conv = cast(nn.Conv2d, module.model.encoder[0])
    bn = cast(nn.BatchNorm2d, module.model.encoder[1])
    assert bn.running_mean is not None
    bn.running_mean.fill_(5.0)
    initial_conv = conv.weight.detach().clone()

    loader = DataLoader(TensorDataset(torch.ones(4, 3, 4, 4) * 3.0), batch_size=2, shuffle=False)
    trainer = lightning.Trainer(
        max_epochs=2,
        accelerator="cpu",
        val_check_interval=1,
        callbacks=[Freeze("encoder", until=1, train_bn=False)],
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(module, train_dataloaders=loader, val_dataloaders=loader)

    # Epoch 0 ran sanity check + validation after every batch without advancing BN stats.
    assert module.bn_tracked_by_epoch[0] == 0
    # Epoch 1 unfroze encoder and resumed updating BN stats and conv weights.
    assert module.bn_tracked_by_epoch[1] == 2
    assert conv.weight.requires_grad is True
    assert bn.weight.requires_grad is True
    assert not torch.equal(conv.weight.detach(), initial_conv)


def test_freeze_preserves_model_author_locked_parameters_across_freeze_and_unfreeze() -> None:
    module = _ToyModule()
    conv = cast(nn.Conv2d, module.model.encoder[0])
    bn = cast(nn.BatchNorm2d, module.model.encoder[1])
    assert conv.bias is not None
    # Author intentionally locked conv.bias and bn.bias before assembly.
    conv.bias.requires_grad = False
    bn.bias.requires_grad = False

    cb = Freeze("encoder", until=1, train_bn=False)
    trainer = cast(lightning.Trainer, SimpleNamespace(max_epochs=2, current_epoch=0, model=module))
    cb.on_fit_start(trainer, module)
    assert conv.weight.requires_grad is False
    assert bn.weight.requires_grad is False

    cb.on_train_epoch_start(cast(lightning.Trainer, SimpleNamespace(max_epochs=2, current_epoch=1)), module)
    assert conv.weight.requires_grad is True
    assert bn.weight.requires_grad is True
    assert conv.bias.requires_grad is False
    assert bn.bias.requires_grad is False

    # With train_bn=True, already-locked BN parameters stay locked instead of being turned on.
    cb_bn = Freeze("encoder", until=None, train_bn=True)
    cb_bn.setup(trainer, module, "fit")
    assert conv.weight.requires_grad is False
    assert bn.weight.requires_grad is True
    assert bn.bias.requires_grad is False


def test_freeze_train_bn_true_leaves_bn_weights_and_stats_trainable() -> None:
    module = _ToyModule()
    conv = cast(nn.Conv2d, module.model.encoder[0])
    bn = cast(nn.BatchNorm2d, module.model.encoder[1])
    assert bn.running_mean is not None
    initial_mean = bn.running_mean.clone()

    cb = Freeze("encoder", until=None, train_bn=True)
    trainer = cast(lightning.Trainer, SimpleNamespace(max_epochs=3, current_epoch=0, model=module))

    # Permanent freeze applies during setup("fit"), not setup("test"), and does not re-freeze in on_fit_start.
    cb.setup(trainer, module, "test")
    assert conv.weight.requires_grad is True

    cb.setup(trainer, module, "fit")
    assert conv.weight.requires_grad is False
    assert bn.weight.requires_grad is True
    assert bn.training is True
    cb.on_fit_start(trainer, module)
    assert conv.weight.requires_grad is False

    _ = module.model.encoder(torch.ones(2, 3, 4, 4) * 3.0)
    assert not torch.equal(bn.running_mean, initial_mean)


def test_freeze_rejects_temporary_freeze_under_ddp_without_unused_parameter_detection() -> None:
    module = _ToyModule()
    ddp_off = _StubDDP(find_unused_parameters=False)
    ddp_on = _StubDDP(find_unused_parameters=True)

    with pytest.raises(ConfigError, match=r"ddp_find_unused_parameters_true"):
        Freeze("encoder", until=1).on_fit_start(
            cast(lightning.Trainer, SimpleNamespace(max_epochs=3, current_epoch=0, model=ddp_off)),
            module,
        )

    # Permanent freeze and DDP with find_unused_parameters=True are both accepted.
    cb_perm = Freeze("encoder", until=None)
    cb_perm.setup(cast(lightning.Trainer, SimpleNamespace(max_epochs=3, current_epoch=0, model=ddp_off)), module, "fit")
    cb_perm.on_fit_start(cast(lightning.Trainer, SimpleNamespace(max_epochs=3, current_epoch=0, model=ddp_off)), module)

    module2 = _ToyModule()
    Freeze("encoder", until=1).on_fit_start(
        cast(lightning.Trainer, SimpleNamespace(max_epochs=3, current_epoch=0, model=ddp_on)),
        module2,
    )


def test_freeze_resolves_fractional_until_and_respects_resume_past_unfreeze_epoch() -> None:
    module = _ToyModule()
    conv = cast(nn.Conv2d, module.model.encoder[0])

    # 0.28 * 100 in IEEE-754 is 28.000000000000004; rounding keeps exact 28.
    cb = Freeze("encoder", until=0.28)
    cb.on_fit_start(cast(lightning.Trainer, SimpleNamespace(max_epochs=100, current_epoch=0, model=module)), module)
    assert cb._until_epoch == 28
    assert conv.weight.requires_grad is False

    # Resuming at epoch 28 leaves encoder trainable even when Lightning reports current_epoch=0 in on_fit_start.
    conv.weight.requires_grad = True
    cb_resumed = Freeze("encoder", until=0.28)
    cb_resumed.on_load_checkpoint(
        cast(lightning.Trainer, SimpleNamespace(max_epochs=100, current_epoch=0, model=module)),
        module,
        {"epoch": 28},
    )
    cb_resumed.on_fit_start(
        cast(lightning.Trainer, SimpleNamespace(max_epochs=100, current_epoch=0, model=module)),
        module,
    )
    assert conv.weight.requires_grad is True

    # Missing max_epochs with fractional until raises ConfigError.
    with pytest.raises(ConfigError, match=r"finite training\.max_epochs >= 1"):
        Freeze("encoder", until=0.5).on_fit_start(
            cast(lightning.Trainer, SimpleNamespace(max_epochs=None, current_epoch=0, model=module)),
            module,
        )


def test_freeze_parameter_paths_permanent_and_scheduled() -> None:
    class _TokenNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cls_token = nn.Parameter(torch.ones(1, 4))
            self.reg_token = nn.Parameter(torch.ones(1, 4))
            self.block = nn.Linear(4, 4, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return cast(torch.Tensor, self.block(x + self.cls_token + self.reg_token))

    class _TokenModule(lightning.LightningModule):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.encoder = _TokenNet()

        def training_step(self, batch: tuple[torch.Tensor, ...], batch_idx: int) -> torch.Tensor:
            del batch_idx
            return cast(torch.Tensor, cast(nn.Module, self.model.encoder)(batch[0]).pow(2).mean())

        def configure_optimizers(self) -> torch.optim.Optimizer:
            return torch.optim.SGD(self.parameters(), lr=0.1)

    loader = DataLoader(TensorDataset(torch.ones(2, 4)), batch_size=2, shuffle=False)

    # Permanent freeze on cls_token + reg_token keeps both unchanged while block updates.
    perm_module = _TokenModule()
    perm_enc = cast(_TokenNet, perm_module.model.encoder)
    init_cls = perm_enc.cls_token.detach().clone()
    init_reg = perm_enc.reg_token.detach().clone()
    init_block = perm_enc.block.weight.detach().clone()
    lightning.Trainer(
        max_epochs=2,
        accelerator="cpu",
        callbacks=[Freeze(["encoder.cls_token", "encoder.reg_token"])],
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    ).fit(perm_module, train_dataloaders=loader)
    torch.testing.assert_close(perm_enc.cls_token, init_cls)
    torch.testing.assert_close(perm_enc.reg_token, init_reg)
    assert not torch.allclose(perm_enc.block.weight, init_block)

    # Scheduled freeze on cls_token keeps it frozen on epoch 0 and unfreezes on epoch 1.
    sched_module = _TokenModule()
    sched_enc = cast(_TokenNet, sched_module.model.encoder)
    init_sched_cls = sched_enc.cls_token.detach().clone()
    cls_after_epoch0: torch.Tensor | None = None

    class _Recorder(lightning.Callback):
        def on_train_epoch_end(self, trainer: lightning.Trainer, pl_module: lightning.LightningModule) -> None:
            nonlocal cls_after_epoch0
            del pl_module
            if trainer.current_epoch == 0:
                cls_after_epoch0 = sched_enc.cls_token.detach().clone()

    lightning.Trainer(
        max_epochs=2,
        accelerator="cpu",
        callbacks=[Freeze("encoder.cls_token", until=1), _Recorder()],
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    ).fit(sched_module, train_dataloaders=loader)
    assert cls_after_epoch0 is not None
    torch.testing.assert_close(cls_after_epoch0, init_sched_cls)
    assert not torch.allclose(sched_enc.cls_token, init_sched_cls)


def test_freeze_keeps_preexisting_eval_bn_in_eval_across_train_and_unfreeze() -> None:
    module = _ToyModule()
    bn = cast(nn.BatchNorm2d, module.model.encoder[1])
    bn.eval()

    cb = Freeze("encoder", until=1, train_bn=False)
    trainer = cast(lightning.Trainer, SimpleNamespace(max_epochs=2, current_epoch=0, model=module))
    cb.on_fit_start(trainer, module)
    assert not bn.training

    # Even if something flips the module back to train() mode, Freeze still keeps the BN in eval().
    module.train()
    assert bn.training
    cb.on_train_epoch_start(trainer, module)
    assert not bn.training

    # Unfreezing restores only BNs that were originally in train() mode.
    cb.on_train_epoch_start(cast(lightning.Trainer, SimpleNamespace(max_epochs=2, current_epoch=1)), module)
    assert not bn.training
