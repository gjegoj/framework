"""Unit tests for HPO search space sampling, dotlist formatting, and grid construction."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import optuna
import pytest
from omegaconf import OmegaConf

from mlfw.config import CategoricalRange, ChoiceRange, ChoiceVariant, FloatRange, IntRange, SearchNode
from mlfw.core import ConfigError
from mlfw.hpo.space import (
    SampledTrial,
    build_grid_search_space,
    format_dotlist_override,
    format_dotlist_value,
    sample_validation_cases,
    suggest_trial,
)


def _assert_exact_value_and_type(actual: Any, expected: Any) -> None:
    assert type(actual) is type(expected), (
        f"type mismatch: got {type(actual).__name__}, expected {type(expected).__name__}"
    )
    assert actual == expected
    if isinstance(expected, dict):
        assert list(actual.keys()) == list(expected.keys())
        for key in expected:
            _assert_exact_value_and_type(actual[key], expected[key])
    elif isinstance(expected, list):
        assert len(actual) == len(expected)
        for item_actual, item_expected in zip(actual, expected, strict=True):
            _assert_exact_value_and_type(item_actual, item_expected)


@pytest.mark.parametrize(
    "value",
    [
        None,
        True,
        False,
        0,
        42,
        1e-5,
        3.14,
        "true",
        "false",
        "null",
        "0",
        "convnext_small.fb_in22k",
        "with space",
        [224, 224],
        {"a": 1, "b": "true"},
    ],
)
def test_format_dotlist_value_roundtrips_through_omegaconf(value: Any) -> None:
    override = format_dotlist_override("k", value)
    parsed_container = OmegaConf.to_container(OmegaConf.from_dotlist([override]), resolve=True)
    assert isinstance(parsed_container, dict)
    _assert_exact_value_and_type(parsed_container["k"], value)


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        object(),
        [1, float("nan")],
        {"bad": float("inf")},
    ],
)
def test_format_dotlist_value_rejects_non_finite_and_unserializable(value: Any) -> None:
    with pytest.raises(ConfigError):
        format_dotlist_value(value)


def test_suggest_trial_prefixes_choice_params_without_collision() -> None:
    search_space: dict[str, SearchNode] = {
        "training.lr": FloatRange(type="float", low=1e-4, high=1e-2, log=True),
        "optimizer": ChoiceRange(
            type="choice",
            variants={
                "adamw": ChoiceVariant(
                    overrides={"training.optimizer._target_": "torch.optim.AdamW"},
                    params={
                        "training.optimizer.weight_decay": FloatRange(type="float", low=1e-5, high=1e-2, log=True),
                    },
                ),
                "sgd": ChoiceVariant(
                    overrides={"training.optimizer._target_": "torch.optim.SGD"},
                    params={
                        "training.optimizer.weight_decay": FloatRange(type="float", low=1e-5, high=1e-3, log=True),
                        "training.optimizer.momentum": FloatRange(type="float", low=0.8, high=0.99),
                    },
                ),
            },
        ),
    }

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
    study.enqueue_trial({"optimizer": "adamw"})
    study.enqueue_trial({"optimizer": "sgd"})
    seen_variants: dict[str, SampledTrial] = {}

    for _ in range(2):
        trial = study.ask()
        sampled = suggest_trial(trial, search_space)
        seen_variants[sampled.params["optimizer"]] = sampled
        study.tell(trial, 0.5)

    assert set(seen_variants) == {"adamw", "sgd"}

    adamw = seen_variants["adamw"]
    assert 'training.optimizer._target_="torch.optim.AdamW"' in adamw.overrides
    assert any(item.startswith("training.optimizer.weight_decay=") for item in adamw.overrides)
    assert "optimizer.adamw/training.optimizer.weight_decay" in adamw.optuna_params
    assert "training.optimizer.weight_decay" in adamw.params
    assert "training.optimizer.momentum" not in adamw.params
    assert adamw.optuna_params["optimizer"] == "adamw"

    sgd = seen_variants["sgd"]
    assert 'training.optimizer._target_="torch.optim.SGD"' in sgd.overrides
    assert any(item.startswith("training.optimizer.weight_decay=") for item in sgd.overrides)
    assert any(item.startswith("training.optimizer.momentum=") for item in sgd.overrides)
    assert "optimizer.sgd/training.optimizer.weight_decay" in sgd.optuna_params
    assert "optimizer.sgd/training.optimizer.momentum" in sgd.optuna_params
    assert "training.optimizer.weight_decay" in sgd.params
    assert "training.optimizer.momentum" in sgd.params
    assert sgd.optuna_params["optimizer"] == "sgd"


def test_suggest_trial_encodes_non_primitive_categorical_for_sqlite(tmp_path: Path) -> None:
    storage_url = f"sqlite:///{tmp_path / 'study.db'}"
    search_space: dict[str, SearchNode] = {
        "vars.image_size": CategoricalRange(type="categorical", choices=[[224, 224], [256, 256]]),
        "vars.meta": CategoricalRange(type="categorical", choices=[{"b": "true", "a": 1}, {"a": 2, "b": "false"}]),
    }

    study = optuna.create_study(
        study_name="sqlite_non_primitive",
        storage=storage_url,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=0),
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # Ignore GC ResourceWarning from unrelated SQLite connections created by earlier tests.
        warnings.simplefilter("ignore", ResourceWarning)
        for _ in range(4):
            trial = study.ask()
            sampled = suggest_trial(trial, search_space)
            assert sampled.params["vars.image_size"] in ([224, 224], [256, 256])
            assert sampled.params["vars.meta"] in ({"b": "true", "a": 1}, {"a": 2, "b": "false"})
            parsed = OmegaConf.to_container(OmegaConf.from_dotlist(sampled.overrides), resolve=True)
            assert isinstance(parsed, dict)
            _assert_exact_value_and_type(parsed["vars"]["image_size"], sampled.params["vars.image_size"])
            _assert_exact_value_and_type(parsed["vars"]["meta"], sampled.params["vars.meta"])
            study.tell(trial, 1.0)

    assert not caught, f"Unexpected warnings: {[str(w.message) for w in caught]}"

    reloaded = optuna.load_study(study_name="sqlite_non_primitive", storage=storage_url)
    expected_image_encoded = {json.dumps([224, 224], sort_keys=True), json.dumps([256, 256], sort_keys=True)}
    expected_meta_encoded = {
        json.dumps({"a": 1, "b": "true"}, sort_keys=True, ensure_ascii=False),
        json.dumps({"a": 2, "b": "false"}, sort_keys=True, ensure_ascii=False),
    }
    for completed in reloaded.trials:
        assert isinstance(completed.params["vars.image_size"], str)
        assert completed.params["vars.image_size"] in expected_image_encoded
        assert isinstance(completed.params["vars.meta"], str)
        assert completed.params["vars.meta"] in expected_meta_encoded


def test_duplicate_encoded_categorical_raises_config_error() -> None:
    search_space: dict[str, SearchNode] = {
        "vars.pair": CategoricalRange(type="categorical", choices=[{"a": 1, "b": 2}, {"b": 2, "a": 1}]),
    }
    study = optuna.create_study()
    trial = study.ask()
    with pytest.raises(ConfigError, match="duplicate"):
        suggest_trial(trial, search_space)

    with pytest.raises(ConfigError, match="duplicate"):
        build_grid_search_space(search_space)


def test_sample_validation_cases_covers_every_choice_variant() -> None:
    search_space: dict[str, SearchNode] = {
        "training.lr": FloatRange(type="float", low=1e-4, high=1e-2, log=True),
        "optimizer": ChoiceRange(
            type="choice",
            variants={
                "adamw": ChoiceVariant(
                    overrides={"training.optimizer._target_": "torch.optim.AdamW"},
                    params={
                        "training.optimizer.weight_decay": FloatRange(type="float", low=1e-5, high=1e-2, log=True),
                        "scheduler": ChoiceRange(
                            type="choice",
                            variants={
                                "cosine": ChoiceVariant(overrides={"training.scheduler._target_": "cosine"}),
                                "step": ChoiceVariant(overrides={"training.scheduler._target_": "step"}),
                            },
                        ),
                    },
                ),
                "sgd": ChoiceVariant(
                    overrides={"training.optimizer._target_": "torch.optim.SGD"},
                    params={
                        "training.optimizer.momentum": FloatRange(type="float", low=0.8, high=0.99),
                    },
                ),
            },
        ),
    }

    cases = sample_validation_cases(search_space)
    assert len(cases) >= 3
    joined = [" | ".join(case) for case in cases]
    assert any(
        'training.optimizer._target_="torch.optim.AdamW"' in c and 'training.scheduler._target_="cosine"' in c
        for c in joined
    )
    assert any(
        'training.optimizer._target_="torch.optim.AdamW"' in c and 'training.scheduler._target_="step"' in c
        for c in joined
    )
    assert any(
        'training.optimizer._target_="torch.optim.SGD"' in c and "training.optimizer.momentum=" in c for c in joined
    )
    assert all(any(item.startswith("training.lr=") for item in case) for case in cases)

    flat_space: dict[str, SearchNode] = {
        "training.lr": FloatRange(type="float", low=1e-4, high=1e-2),
        "data.batch_size": IntRange(type="int", low=16, high=64, step=16),
        "vars.image_size": CategoricalRange(type="categorical", choices=[[224, 224], [256, 256]]),
    }
    flat_cases = sample_validation_cases(flat_space)
    assert len(flat_cases) == 1
    assert flat_cases[0] == [
        "training.lr=0.0001",
        "data.batch_size=16",
        "vars.image_size=[224, 224]",
    ]


def test_build_grid_search_space_discrete_and_rejects_continuous() -> None:
    search_space: dict[str, SearchNode] = {
        "vars.image_size": CategoricalRange(type="categorical", choices=[[224, 224], [256, 256]]),
        "data.batch_size": IntRange(type="int", low=16, high=48, step=16),
        "training.dropout": FloatRange(type="float", low=0.1, high=0.3, step=0.1),
        "model": ChoiceRange(
            type="choice",
            variants={
                "small": ChoiceVariant(overrides={"model.backbone": "resnet18"}),
                "base": ChoiceVariant(overrides={"model.backbone": "resnet50"}),
            },
        ),
    }

    grid, grid_size = build_grid_search_space(search_space)
    assert grid == {
        "vars.image_size": ["[224, 224]", "[256, 256]"],
        "data.batch_size": [16, 32, 48],
        "training.dropout": [0.1, 0.2, 0.3],
        "model": ["small", "base"],
    }
    assert grid_size == 2 * 3 * 3 * 2

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.GridSampler(grid))
    seen_combinations: set[tuple[Any, ...]] = set()

    def _objective(trial: optuna.Trial) -> float:
        sampled = suggest_trial(trial, search_space)
        seen_combinations.add(
            (
                tuple(sampled.params["vars.image_size"]),
                sampled.params["data.batch_size"],
                sampled.params["training.dropout"],
                sampled.params["model"],
            )
        )
        return 0.5

    study.optimize(_objective, n_trials=grid_size)
    assert len(seen_combinations) == grid_size

    with pytest.raises(ConfigError, match="step"):
        build_grid_search_space({"training.lr": FloatRange(type="float", low=1e-4, high=1e-2)})

    with pytest.raises(ConfigError, match="nested"):
        build_grid_search_space(
            {
                "optimizer": ChoiceRange(
                    type="choice",
                    variants={
                        "adamw": ChoiceVariant(
                            overrides={"training.optimizer._target_": "torch.optim.AdamW"},
                            params={
                                "training.optimizer.weight_decay": FloatRange(
                                    type="float", low=1e-5, high=1e-2, step=1e-5
                                )
                            },
                        )
                    },
                )
            }
        )
