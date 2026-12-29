"""Local image classification fixtures."""

import json
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image

from mlfw.core import Curve, ExperimentTracker, HtmlTracker, Matrix


class HtmlRecordingTracker(ExperimentTracker, HtmlTracker):
    """Minimal in-memory tracker recording uploaded HTML reports and run completion status."""

    def __init__(self) -> None:
        self.pages: list[tuple[str, str, str, int]] = []
        self.finishes: list[bool] = []

    def start(self, config: Mapping[str, Any]) -> None:
        pass

    def log_scalar(self, key: str, value: float, *, step: int, class_series: tuple[str, str] | None = None) -> None:
        pass

    def log_curve(self, title: str, series: str, curve: Curve, *, step: int) -> None:
        pass

    def log_matrix(self, title: str, matrix: Matrix, *, step: int) -> None:
        pass

    def log_html(self, title: str, series: str, html: str, *, step: int) -> None:
        self.pages.append((title, series, html, step))

    def finish(self, *, failed: bool) -> None:
        self.finishes.append(failed)


def extract_html_payload(html_doc: str, *, script_id: str) -> dict[str, Any]:
    """Assert an HTML report is self-contained and parse its embedded JSON script payload."""
    assert html_doc.startswith("<!doctype html>")
    assert not re.search(r'(src|href)\s*=\s*["\']https?://', html_doc)
    pattern = rf'<script id="{re.escape(script_id)}" type="application/json">(.*?)</script>'
    match = re.search(pattern, html_doc, re.DOTALL)
    assert match is not None
    payload: dict[str, Any] = json.loads(match.group(1))
    return payload


@pytest.fixture
def classification_config(tmp_path: Path) -> Callable[[], Path]:
    def write() -> Path:
        image_dir = tmp_path / "images"
        image_dir.mkdir()
        rows: list[dict[str, str]] = []
        for index in range(24):
            label = "dark" if index % 2 == 0 else "bright"
            value = 20 + index if label == "dark" else 180 + index
            filename = f"{index}.png"
            pixels = np.full((16, 16, 3), value, dtype=np.uint8)
            Image.fromarray(pixels).save(image_dir / filename)
            split = "train" if index < 12 else "val" if index < 18 else "test"
            rows.append({"path": filename, "label": label, "split": split})
        manifest = tmp_path / "data.csv"
        pd.DataFrame(rows).to_csv(manifest, index=False)

        config = {
            "run": {"name": "classification-e2e", "seed": 7, "output_dir": str(tmp_path / "output")},
            "data": {
                "source": {"_target_": "table", "path": str(manifest)},
                "split": {"_target_": "column", "column": "split"},
                "inputs": {"image": {"_target_": "image", "column": "path", "root_dir": str(image_dir)}},
                "loader": {"batch_size": 4, "num_workers": 0, "pin_memory": False},
            },
            "transforms": {
                stage: {
                    "_target_": "albumentations",
                    "steps": [
                        {"_target_": "Normalize", "mean": [0.0, 0.0, 0.0], "std": [1.0, 1.0, 1.0]},
                        {"_target_": "ToTensorV2"},
                    ],
                }
                for stage in ("train", "val", "test")
            },
            # Keep all ResNet stages, but shrink the weights written to checkpoints and exported models.
            "model": {
                "_target_": "timm",
                "model_name": "resnet18",
                "pretrained": False,
                "channels": [16, 32, 64, 128],
            },
            "tasks": {
                "shade": {
                    "_target_": "classification",
                    "target_encoder": {"_target_": "label", "column": "label", "classes": ["dark", "bright"]},
                    "metrics": {"accuracy": {"_target_": "MulticlassAccuracy"}},
                },
            },
            "training": {
                "optimizer": {"_target_": "SGD", "lr": 0.01},
                "max_epochs": 1,
                "accelerator": "cpu",
                "devices": 1,
            },
            "callbacks": {
                "checkpoint": {
                    "_target_": "ModelCheckpoint",
                    "dirpath": str(tmp_path / "checkpoints"),
                    "filename": "best",
                    "monitor": "val/loss",
                    "mode": "min",
                    "save_last": False,
                },
            },
        }
        path = tmp_path / "classification.yaml"
        path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        return path

    return write
