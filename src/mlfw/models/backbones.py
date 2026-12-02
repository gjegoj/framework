"""Backbone component registrations."""

from __future__ import annotations

from functools import partial

from timm import create_model

from mlfw.models.registry import backbone_registry

create_timm_backbone = partial(create_model, num_classes=0)
backbone_registry.register("timm")(create_timm_backbone)
