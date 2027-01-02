"""Unit tests for centralized strict component parameter type checking."""

from __future__ import annotations

import enum
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import pytest
import torch
from torch import nn

from mlfw.config import ComponentConfig, instantiate, load_config, validate_component
from mlfw.config._typecheck import validate_param_types
from mlfw.core import ConfigError, Registry, TargetInfo
from mlfw.data.encoders.vocabulary import ClassVocabulary
from mlfw.data.splits import ColumnSplit
from mlfw.pipeline import validate_experiment

CONFIGS_ROOT = Path(__file__).resolve().parents[3] / "configs"


class _Mode(enum.StrEnum):
    FAST = "fast"
    ACCURATE = "accurate"


class _SingleMember(enum.StrEnum):
    ONLY = "only"


type _FloatPair = tuple[float, float]
type _RecursiveAlias = list[_RecursiveAlias] | int


def _accepts_types(
    *,
    flag: bool = False,
    count: int = 1,
    rate: float = 0.5,
    name: str = "x",
    location: Path = Path("a"),
    mode: _Mode = _Mode.FAST,
    single: _SingleMember = _SingleMember.ONLY,
    image_format: Literal["webp", "jpeg", "png"] = "png",
    names: Sequence[str] = (),
    betas: tuple[float, float] = (0.9, 0.999),
    weights: tuple[float, ...] = (1.0,),
    opt_pair: tuple[float, float] | None = None,
    pair_list: list[tuple[int, int]] = [],  # noqa: B006
    pair_seq: Sequence[tuple[int, int]] = (),
    pair_map: Mapping[str, tuple[int, int]] = {},
    alias_pair: _FloatPair = (0.1, 0.2),
    mixed_union: int | str = 0,
    opt_count: int | None = None,
) -> None:
    del (
        flag,
        count,
        rate,
        name,
        location,
        mode,
        single,
        image_format,
        names,
        betas,
        weights,
        opt_pair,
        pair_list,
        pair_seq,
        pair_map,
        alias_pair,
        mixed_union,
        opt_count,
    )


def _accepts_vocab(classes: ClassVocabulary) -> None:
    del classes


def _accepts_skipped(
    *,
    anything: Any = None,
    callback: Callable[[int], int] | None = None,
    module: nn.Module | None = None,
    target_info: TargetInfo | None = None,
    tensor: torch.Tensor | None = None,
    bare_list: list = [],  # noqa: B006
    bare_dict: dict = {},  # noqa: B006
    list_of_any: list[Any] = [],  # noqa: B006
    recursive: _RecursiveAlias = 0,
    union_with_any: int | Any = 0,
) -> None:
    del (
        anything,
        callback,
        module,
        target_info,
        tensor,
        bare_list,
        bare_dict,
        list_of_any,
        recursive,
        union_with_any,
    )


def _with_unresolvable_ref(value: MissingForwardRefType) -> None:  # type: ignore[name-defined]  # noqa: F821
    del value


class _PathHolder:
    def __init__(self, location: Path) -> None:
        self.location = location


class _NestedHolder:
    def __init__(self, child: int, items: list[int] | None = None) -> None:
        self.child = child
        self.items = items


def _reject_path(value: object) -> Path:
    raise ValueError(f"Cannot convert {value!r} to a path")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"flag": True},
        {"count": 3},
        {"rate": 1},
        {"rate": 0.25},
        {"location": "data/file.csv"},
        {"location": Path("data/file.csv")},
        {"mode": "fast"},
        {"mode": _Mode.ACCURATE},
        {"single": "only"},
        {"single": _SingleMember.ONLY},
        {"image_format": "webp"},
        {"names": ["a", "b"]},
        {"names": ("a", "b")},
        {"weights": [0.5, 1.5, 2.0]},
        {"opt_pair": None},
        {"opt_pair": [0.9, 0.999]},
        {"pair_list": [[1, 2], [3, 4]]},
        {"pair_seq": [[1, 2]]},
        {"pair_seq": ([1, 2],)},
        {"pair_map": {"a": [1, 2]}},
        {"alias_pair": [0.2, 0.8]},
        {"mixed_union": 4},
        {"mixed_union": "four"},
        {"opt_count": None},
    ],
)
def test_validate_param_types_accepts_valid_config_values(kwargs: dict[str, Any]) -> None:
    validate_param_types(_accepts_types, kwargs, {}, label="dummy")


def test_validate_param_types_converts_list_for_fixed_tuple_without_mutating_input() -> None:
    raw_betas = [0.9, 0.999]
    raw_pair_list = [[1, 2], [3, 4]]
    raw_pair_map = {"a": [5, 6]}
    kwargs: dict[str, Any] = {
        "betas": raw_betas,
        "pair_list": raw_pair_list,
        "pair_map": raw_pair_map,
    }
    validate_param_types(_accepts_types, kwargs, {}, label="radam")

    assert kwargs["betas"] is raw_betas
    assert raw_betas == [0.9, 0.999]
    assert isinstance(raw_betas, list)
    assert raw_pair_list == [[1, 2], [3, 4]]
    assert all(isinstance(item, list) for item in raw_pair_list)
    assert raw_pair_map == {"a": [5, 6]}
    assert isinstance(raw_pair_map["a"], list)


@pytest.mark.parametrize("classes", [{"0": "cat"}, {0: "cat"}, ["cat", "dog"], "classes.txt", Path("classes.txt")])
def test_validate_param_types_accepts_class_vocabulary_variants(classes: object) -> None:
    validate_param_types(_accepts_vocab, {"classes": classes}, {}, label="label")


@pytest.mark.parametrize("mapping", [{"tr": "train"}, {0: "train"}, None])
def test_validate_param_types_accepts_column_split_mapping_variants(mapping: object) -> None:
    validate_param_types(ColumnSplit, {"mapping": mapping}, {}, label="column")


@pytest.mark.parametrize(
    ("param", "value"),
    [
        ("count", True),
        ("rate", True),
        ("count", 1.5),
        ("count", "1"),
        ("rate", "0.5"),
        ("flag", 1),
        ("flag", "yes"),
        ("names", "abc"),
        ("betas", [0.9]),
        ("betas", [True, 0.999]),
        ("betas", 42),
        ("rate", float("nan")),
        ("rate", float("inf")),
        ("rate", float("-inf")),
        ("image_format", "bmp"),
        ("mode", "bad"),
        ("single", "bad"),
        ("location", 123),
        ("opt_count", "2"),
    ],
)
def test_validate_param_types_rejects_invalid_values_with_context(param: str, value: object) -> None:
    with pytest.raises(ConfigError) as exc_info:
        validate_param_types(_accepts_types, {param: value}, {}, label="sample_comp")

    message = str(exc_info.value)
    assert "sample_comp" in message
    assert param in message
    assert "errors.pydantic.dev" not in message


def test_validate_param_types_skips_non_config_and_unresolvable_annotations() -> None:
    validate_param_types(
        _accepts_skipped,
        {
            "anything": object(),
            "callback": "not-callable",
            "module": "not-a-module",
            "target_info": "not-target-info",
            "tensor": [[1.0, 2.0]],
            "bare_list": "not-a-list",
            "bare_dict": "not-a-dict",
            "list_of_any": [object()],
            "recursive": "not-recursive",
            "union_with_any": object(),
        },
        {},
        label="skipped",
    )
    validate_param_types(_with_unresolvable_ref, {"value": "anything"}, {}, label="forward_ref")


def test_validate_param_types_skips_types_present_in_coercers() -> None:
    validate_param_types(_PathHolder, {"location": "data/birds.csv"}, {Path: _reject_path}, label="path_holder")
    with pytest.raises(ConfigError, match=r"Failed to coerce parameter 'location' of '.*_PathHolder'") as exc_info:
        instantiate(
            ComponentConfig(target=f"{__name__}._PathHolder", location="data/birds.csv"),
            coercers={Path: _reject_path},
        )
    assert isinstance(exc_info.value.__cause__, ValueError)


def test_validate_component_skips_nested_targets_in_dict_and_list() -> None:
    reg: Registry[object] = Registry("test")
    reg.register("holder")(_NestedHolder)
    reg.register("leaf")(lambda value=1: value)

    validate_component(
        ComponentConfig(
            target="holder",
            child={"_target_": "leaf", "value": 2},
            items=[{"_target_": "leaf", "value": 3}],
        ),
        reg,
        section="section.holder",
    )
    validate_component(
        ComponentConfig(
            target="holder",
            child=ComponentConfig(target="leaf", value=2),
        ),
        reg,
        section="section.holder",
    )


def test_validate_experiment_catches_ema_use_buffers_type_error_before_loading_data() -> None:
    config = load_config(
        CONFIGS_ROOT / "classification.yaml",
        overrides=[
            "data.source.path=does_not_exist.csv",
            'callbacks.ema={_target_: ema, use_buffers: "yes"}',
        ],
    )
    with pytest.raises(ConfigError, match=r"\[callbacks\.ema\].*ema.*use_buffers"):
        validate_experiment(config)


def test_validate_experiment_catches_samples_image_format_literal_error_before_loading_data() -> None:
    config = load_config(
        CONFIGS_ROOT / "classification.yaml",
        overrides=[
            "data.source.path=does_not_exist.csv",
            "callbacks.samples={_target_: samples, image_format: bmp}",
        ],
    )
    with pytest.raises(ConfigError, match=r"\[callbacks\.samples\].*samples.*image_format"):
        validate_experiment(config)


def test_validate_experiment_accepts_radam_betas_list() -> None:
    config = load_config(
        CONFIGS_ROOT / "classification.yaml",
        overrides=["training.optimizer={_target_: RAdam, lr: 0.001, betas: [0.9, 0.999]}"],
    )
    validate_experiment(config)


def test_validate_component_rejects_narrowed_literal_params() -> None:
    from mlfw.export.backends.tensorrt import TensorRtExporter
    from mlfw.losses.distillation import LogitKLLoss

    reg: Registry[object] = Registry("test")
    reg.register("tensorrt")(TensorRtExporter)
    reg.register("logit_kl")(LogitKLLoss)

    with pytest.raises(ConfigError, match=r"tensorrt.*precision"):
        validate_component(ComponentConfig(target="tensorrt", precision="bf16"), reg, section="export.trt")
    with pytest.raises(ConfigError, match=r"logit_kl.*mode"):
        validate_component(ComponentConfig(target="logit_kl", mode="regression"), reg, section="tasks.x.loss")
