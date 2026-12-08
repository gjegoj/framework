"""Trainable task definitions."""

from mlfw.tasks.base import Task, TaskResult
from mlfw.tasks.classification import BinaryClassificationTask, ClassificationTask, MultilabelTask
from mlfw.tasks.registry import task_registry
from mlfw.tasks.regression import RegressionTask
from mlfw.tasks.segmentation import BinarySegmentationTask, SegmentationTask

__all__ = [
    "BinaryClassificationTask",
    "BinarySegmentationTask",
    "ClassificationTask",
    "MultilabelTask",
    "RegressionTask",
    "SegmentationTask",
    "Task",
    "TaskResult",
    "task_registry",
]
