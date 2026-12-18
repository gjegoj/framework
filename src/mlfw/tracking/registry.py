"""Experiment tracking destinations."""

from mlfw.core import CATALOG, Category, ExperimentTracker, Registry

tracker_registry: Registry[ExperimentTracker] = CATALOG.registry(Category.TRACKING)
