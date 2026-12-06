"""Trainable objectives."""

from mlfw.tasks.base import Objective, ObjectiveResult
from mlfw.tasks.classification import ClassificationObjective
from mlfw.tasks.registry import task_registry
from mlfw.tasks.segmentation import SegmentationObjective

__all__ = ["ClassificationObjective", "Objective", "ObjectiveResult", "SegmentationObjective", "task_registry"]
