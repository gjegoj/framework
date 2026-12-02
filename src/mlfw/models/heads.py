"""Prediction head component registrations."""

from torch import nn

from mlfw.core import CATALOG

CATALOG.registry("heads").register("linear")(nn.Linear)
