"""Callback component registrations."""

from mlfw.callbacks.anneal import Anneal
from mlfw.callbacks.ema import EMA
from mlfw.callbacks.freeze import Freeze
from mlfw.callbacks.model_summary import TreeModelSummary
from mlfw.callbacks.progress import MetricsProgressBar
from mlfw.callbacks.registry import callback_registry

__all__ = ["EMA", "Anneal", "Freeze", "MetricsProgressBar", "TreeModelSummary", "callback_registry"]
