"""Backbone component registrations."""

from functools import partial

from timm import create_model

from mlfw.core import CATALOG

CATALOG.registry("backbones").register("timm")(partial(create_model, num_classes=0))
