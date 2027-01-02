"""Registry of task loss modules (torch.nn + segmentation_models_pytorch.losses fallbacks and aliases)."""

from __future__ import annotations

from typing import Any

from segmentation_models_pytorch import losses as smp_losses
from torch import nn
from torch.nn.modules.loss import _Loss

from mlfw.core import CATALOG, Category, Registry


def is_torch_loss(obj: Any) -> bool:
    """Return True when ``obj`` is a concrete ``torch.nn`` / SMP ``_Loss`` subclass."""
    return isinstance(obj, type) and issubclass(obj, _Loss) and obj is not _Loss


loss_registry: Registry[nn.Module] = CATALOG.registry(
    Category.LOSSES,
    fallback_modules=("torch.nn", "segmentation_models_pytorch.losses"),
    fallback_filter=is_torch_loss,
    injected_params=(
        "ignore_index",
        "num_classes",
        "mode",
        "embedding_dim",
        "bin_centers",
        "leaf_classes",
        "class_priors",
    ),
)
loss_registry.register("mse")(nn.MSELoss)
loss_registry.register("l1")(nn.L1Loss)
loss_registry.register("smooth_l1")(nn.SmoothL1Loss)
loss_registry.register("huber")(nn.HuberLoss)
loss_registry.register("dice")(smp_losses.DiceLoss)
loss_registry.register("iou")(smp_losses.JaccardLoss)
loss_registry.register("tversky")(smp_losses.TverskyLoss)
loss_registry.register("lovasz")(smp_losses.LovaszLoss)
