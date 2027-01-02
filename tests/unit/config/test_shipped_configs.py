"""Validate every shipped YAML configuration under configs/ without loading data or models."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from mlfw.config import ExperimentConfig, format_config_yaml, load_config, load_hpo_config
from mlfw.hpo import validate_hpo
from mlfw.pipeline import validate_experiment

CONFIGS_ROOT = Path(__file__).resolve().parents[3] / "configs"
_ALL_CONFIGS = sorted(CONFIGS_ROOT.rglob("*.yaml"), key=lambda path: path.relative_to(CONFIGS_ROOT).as_posix())
HPO_CONFIGS = [path for path in _ALL_CONFIGS if path.relative_to(CONFIGS_ROOT).parts[0] == "hpo"]
SHIPPED_CONFIGS = [path for path in _ALL_CONFIGS if path.relative_to(CONFIGS_ROOT).parts[0] != "hpo"]
CANONICAL_TOP_LEVEL_KEYS: tuple[str, ...] = (
    "extends",
    "vars",
    "run",
    "model",
    "data",
    "tasks",
    "distillation",
    "training",
    "transforms",
    "callbacks",
    "tracking",
    "export",
)


def test_shipped_configs_cover_root_tasks_and_recipes() -> None:
    rel_paths = [path.relative_to(CONFIGS_ROOT) for path in SHIPPED_CONFIGS]
    assert any(len(path.parts) == 1 for path in rel_paths)
    assert any(path.parts[0] == "tasks" for path in rel_paths)
    assert any(path.parts[0] == "recipes" for path in rel_paths)
    assert HPO_CONFIGS, "Expected at least one shipped HPO config under configs/hpo/."


def test_experiment_config_and_formatted_yaml_follow_canonical_key_order() -> None:
    expected = CANONICAL_TOP_LEVEL_KEYS[2:]
    assert tuple(ExperimentConfig.model_fields) == expected
    formatted = yaml.safe_load(format_config_yaml(load_config(CONFIGS_ROOT / "classification.yaml")))
    assert isinstance(formatted, dict)
    assert tuple(formatted) == expected


@pytest.mark.parametrize(
    "config_path",
    SHIPPED_CONFIGS,
    ids=[path.relative_to(CONFIGS_ROOT).as_posix() for path in SHIPPED_CONFIGS],
)
def test_shipped_config_validates_and_orders_keys(config_path: Path) -> None:
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert isinstance(raw, dict)
    unknown = set(raw) - set(CANONICAL_TOP_LEVEL_KEYS)
    assert not unknown, f"{config_path.name} has unknown top-level keys: {sorted(unknown)}"
    indices = [CANONICAL_TOP_LEVEL_KEYS.index(key) for key in raw]
    assert indices == sorted(indices), (
        f"{config_path.name} top-level keys {list(raw)} do not match canonical order {list(CANONICAL_TOP_LEVEL_KEYS)}"
    )
    validate_experiment(load_config(config_path))


@pytest.mark.parametrize(
    "config_path",
    SHIPPED_CONFIGS,
    ids=[path.relative_to(CONFIGS_ROOT).as_posix() for path in SHIPPED_CONFIGS],
)
def test_shipped_config_json_round_trip_validates(config_path: Path, tmp_path: Path) -> None:
    rendered = format_config_yaml(load_config(config_path))
    round_trip_path = tmp_path / config_path.name
    round_trip_path.write_text(rendered, encoding="utf-8")
    validate_experiment(load_config(round_trip_path))


@pytest.mark.parametrize(
    "config_path",
    HPO_CONFIGS,
    ids=[path.relative_to(CONFIGS_ROOT).as_posix() for path in HPO_CONFIGS],
)
def test_shipped_hpo_config_validates(config_path: Path) -> None:
    validate_hpo(load_hpo_config(config_path))
