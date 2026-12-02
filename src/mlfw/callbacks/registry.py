"""Native Lightning callback registry."""

from mlfw.core import CATALOG

CATALOG.registry("callbacks", fallback_modules=("lightning.pytorch.callbacks",))
