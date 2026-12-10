"""Trainable task definitions."""

from mlfw.tasks.base import Task, TaskResult
from mlfw.tasks.classification import BinaryClassificationTask, ClassificationTask, MultilabelTask
from mlfw.tasks.metric_learning import MetricLearningTask
from mlfw.tasks.registry import task_registry
from mlfw.tasks.regression import BinnedRegressionTask, RegressionTask
from mlfw.tasks.segmentation import BinarySegmentationTask, SegmentationTask

__all__ = [
    "BinaryClassificationTask",
    "BinarySegmentationTask",
    "BinnedRegressionTask",
    "ClassificationTask",
    "MetricLearningTask",
    "MultilabelTask",
    "RegressionTask",
    "SegmentationTask",
    "Task",
    "TaskResult",
    "task_registry",
]
