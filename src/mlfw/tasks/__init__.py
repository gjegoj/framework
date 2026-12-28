"""Trainable task definitions."""

from mlfw.tasks.base import MetricInputs, Task, TaskExport, TaskResult
from mlfw.tasks.classification import BinaryClassificationTask, ClassificationTask, MultilabelTask
from mlfw.tasks.contrastive import ContrastiveTask
from mlfw.tasks.metric_learning import MetricLearningTask
from mlfw.tasks.ranking import RankingTask
from mlfw.tasks.registry import task_registry
from mlfw.tasks.regression import BinnedRegressionTask, RegressionTask
from mlfw.tasks.segmentation import BinarySegmentationTask, SegmentationTask

__all__ = [
    "BinaryClassificationTask",
    "BinarySegmentationTask",
    "BinnedRegressionTask",
    "ClassificationTask",
    "ContrastiveTask",
    "MetricInputs",
    "MetricLearningTask",
    "MultilabelTask",
    "RankingTask",
    "RegressionTask",
    "SegmentationTask",
    "Task",
    "TaskExport",
    "TaskResult",
    "task_registry",
]
