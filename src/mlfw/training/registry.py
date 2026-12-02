"""Native optimizer and scheduler component registries."""

from mlfw.core import CATALOG

CATALOG.registry("optimizers", fallback_modules=("torch.optim",))
CATALOG.registry("schedulers", fallback_modules=("torch.optim.lr_scheduler",))
