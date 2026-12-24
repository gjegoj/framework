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


class Layout(StrEnum):
    """Tensor rank contract at model and objective boundaries."""

    GLOBAL = "global"  # [B, C] — one vector per sample
    SPATIAL = "spatial"  # [B, C, H, W] — dense 2D feature or logit map
    TOKENS = "tokens"  # [B, N, C] — sequence of token vectors


class Category(StrEnum):
    """Canonical component registry categories shared across config, capabilities, and pipeline."""

    SOURCES = "sources"
    SPLITS = "splits"
    INPUTS = "inputs"
    TARGETS = "targets"
    SAMPLERS = "samplers"
    TRANSFORMS = "transforms"
    MODELS = "models"
    ADAPTERS = "adapters"
    PROJECTIONS = "projections"
    HEADS = "heads"
    TASKS = "tasks"
    LOSSES = "losses"
    METRICS = "metrics"
    OPTIMIZERS = "optimizers"
    SCHEDULERS = "schedulers"
    CALLBACKS = "callbacks"
    TRACKING = "tracking"
    EXPORT = "export"


class ArtifactKind(StrEnum):
    """Semantic category of a run file delivered to an artifact tracker."""

    CONFIG = "config"
    CHECKPOINT = "checkpoint"
    EXPORT = "export"
    ARTIFACT = "artifact"
