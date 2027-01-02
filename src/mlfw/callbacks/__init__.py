"""Callback component registrations."""

from mlfw.callbacks._schedule import resolve_epoch_threshold
from mlfw.callbacks.anneal import Anneal
from mlfw.callbacks.dataset_summary import DatasetSummary
from mlfw.callbacks.ema import EMA
from mlfw.callbacks.freeze import Freeze
from mlfw.callbacks.model_summary import TreeModelSummary
from mlfw.callbacks.progress import MetricsProgressBar
from mlfw.callbacks.registry import callback_registry
from mlfw.callbacks.samples import (
    SUPPORTED_PREVIEW_KINDS,
    ImageNormalization,
    PreviewKind,
    SampleGrid,
    TaskPreview,
)

__all__ = [
    "EMA",
    "SUPPORTED_PREVIEW_KINDS",
    "Anneal",
    "DatasetSummary",
    "Freeze",
    "ImageNormalization",
    "MetricsProgressBar",
    "PreviewKind",
    "SampleGrid",
    "TaskPreview",
    "TreeModelSummary",
    "callback_registry",
    "resolve_epoch_threshold",
]
