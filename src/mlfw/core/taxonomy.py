"""Closed domain vocabularies shared across framework packages."""

from __future__ import annotations

from enum import StrEnum


class Stage(StrEnum):
    """Execution phase and corresponding default split name."""

    TRAIN = "train"
    VAL = "val"
    TEST = "test"


class Modality(StrEnum):
    """Supported dataset input stream modalities."""

    IMAGE = "image"
    TEXT = "text"
    TABULAR = "tabular"


class Geometry(StrEnum):
    """How raw values participate in spatial transforms before encoding."""

    NONE = "none"
    IMAGE = "image"
    MASK = "mask"


class Category(StrEnum):
    """Canonical component registry categories shared across config, capabilities, and pipeline."""

    SOURCES = "sources"
    SPLITS = "splits"
    INPUTS = "inputs"
    TARGETS = "targets"
    SAMPLERS = "samplers"
    TRANSFORMS = "transforms"
    BACKBONES = "backbones"
    HEADS = "heads"
    TASKS = "tasks"
    LOSSES = "losses"
    METRICS = "metrics"
    OPTIMIZERS = "optimizers"
    SCHEDULERS = "schedulers"
    CALLBACKS = "callbacks"
    TRACKING = "tracking"
    EXPORT = "export"
