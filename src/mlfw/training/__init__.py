"""Lightning training module, DataLoader adapter, and native optimization registrations."""

from mlfw.training.data import TrainingData
from mlfw.training.distillation import Distillation, DistillationTerm
from mlfw.training.logger import TrackerLogger
from mlfw.training.metrics import TaskMetricGroups
from mlfw.training.module import TrainingModule
from mlfw.training.registry import optimizer_registry, scheduler_registry
from mlfw.training.schedulers import WarmupCosineLR

__all__ = [
    "Distillation",
    "DistillationTerm",
    "TaskMetricGroups",
    "TrackerLogger",
    "TrainingData",
    "TrainingModule",
    "WarmupCosineLR",
    "optimizer_registry",
    "scheduler_registry",
]
