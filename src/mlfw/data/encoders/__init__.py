"""Input and target encoders for tabular vision and multimodal datasets."""

from mlfw.core import InputEncoder, TargetEncoder
from mlfw.data.encoders.base import single_threaded_cv2, to_contiguous_tensor
from mlfw.data.encoders.continuous import ContinuousEncoder
from mlfw.data.encoders.identity import IdentityEncoder
from mlfw.data.encoders.image import ImageEncoder
from mlfw.data.encoders.label import LabelEncoder
from mlfw.data.encoders.mask import MaskEncoder, MaskInputEncoder
from mlfw.data.encoders.multilabel import MultilabelEncoder
from mlfw.data.encoders.raw import RawEncoder
from mlfw.data.encoders.text import TextEncoder
from mlfw.data.encoders.vocabulary import ClassVocabulary
from mlfw.data.registry import input_registry, target_registry

__all__ = [
    "ClassVocabulary",
    "ContinuousEncoder",
    "IdentityEncoder",
    "ImageEncoder",
    "InputEncoder",
    "LabelEncoder",
    "MaskEncoder",
    "MaskInputEncoder",
    "MultilabelEncoder",
    "RawEncoder",
    "TargetEncoder",
    "TextEncoder",
    "input_registry",
    "single_threaded_cv2",
    "target_registry",
    "to_contiguous_tensor",
]
