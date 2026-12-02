"""Trainable objectives."""

from mlfw.tasks.base import Objective, ObjectiveResult
from mlfw.tasks.classification import ClassificationObjective
from mlfw.tasks.registry import task_registry

__all__ = ["ClassificationObjective", "Objective", "ObjectiveResult", "task_registry"]
