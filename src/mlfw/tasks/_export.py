"""Reusable postprocessing modules returned by ``Task.export_postprocess``."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from mlfw.losses import expected_bin_value

if TYPE_CHECKING:
    from mlfw.tasks.base import Task


class Softmax(nn.Module):
    """Apply FP32 softmax along ``dim``."""

    def __init__(self, dim: int = 1) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, output: Tensor) -> Tensor:
        return output.softmax(dim=self.dim, dtype=torch.float32)


class Sigmoid(nn.Module):
    """Apply FP32 elementwise sigmoid."""

    def forward(self, output: Tensor) -> Tensor:
        return output.float().sigmoid()


class L2Normalize(nn.Module):
    """L2-normalize embeddings along ``dim`` in FP32 and cast back to input dtype."""

    def __init__(self, dim: int = -1) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, output: Tensor) -> Tensor:
        return F.normalize(output.float(), dim=self.dim).to(dtype=output.dtype)


class BinnedExpected(nn.Module):
    """Decode flattened bin logits ``(B, D * K)`` into expected continuous values ``(B, D)``."""

    bin_centers: Tensor

    def __init__(self, bin_centers: Tensor, num_outputs: int, num_bins: int) -> None:
        super().__init__()
        self.register_buffer("bin_centers", bin_centers.detach().clone().float(), persistent=False)
        self.num_outputs = num_outputs
        self.num_bins = num_bins

    def forward(self, output: Tensor) -> Tensor:
        return expected_bin_value(output.unflatten(1, (self.num_outputs, self.num_bins)), self.bin_centers)


class BinnedSoftmax(nn.Module):
    """Convert flattened bin logits ``(B, D * K)`` into per-output bin probabilities."""

    def __init__(self, num_outputs: int, num_bins: int) -> None:
        super().__init__()
        self.num_outputs = num_outputs
        self.num_bins = num_bins

    def forward(self, output: Tensor) -> Tensor:
        probs: Tensor = output.unflatten(1, (self.num_outputs, self.num_bins)).softmax(dim=-1, dtype=torch.float32)
        return probs.squeeze(1) if self.num_outputs == 1 else probs


class TaskPredict(nn.Module):
    """Wrap a ``Task`` as a submodule so export moves its buffers and manages ``eval()`` mode.

    Excludes ``task.loss`` from the registered module view so training-only loss weights are
    never serialized into exported ``.pt2`` or ``.pt`` artifacts.
    """

    def __init__(self, task: Task) -> None:
        super().__init__()
        view = copy.copy(task)
        view._modules = {name: module for name, module in task._modules.items() if name != "loss"}
        view.__dict__["loss"] = None
        self.task = view

    def forward(self, output: Tensor) -> Tensor:
        return self.task.predict(output)
