"""Trainable objectives."""

from mlfw.tasks.base import Objective, ObjectiveResult
from mlfw.tasks.classification import ClassificationObjective

__all__ = ["ClassificationObjective", "Objective", "ObjectiveResult"]
