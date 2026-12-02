"""Prediction head component registrations."""

from __future__ import annotations

from torch import nn

from mlfw.models.registry import head_registry

head_registry.register("linear")(nn.Linear)
