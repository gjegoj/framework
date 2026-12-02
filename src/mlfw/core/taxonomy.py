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


class Geometry(StrEnum):
    """How raw values participate in spatial transforms before encoding."""

    NONE = "none"
    IMAGE = "image"
    MASK = "mask"
