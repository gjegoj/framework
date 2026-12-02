"""Native TorchMetrics component registry."""

from mlfw.core import CATALOG

CATALOG.registry("metrics", fallback_modules=("torchmetrics", "torchmetrics.classification"))
