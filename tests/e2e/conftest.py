"""Local image classification fixtures."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image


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
            "model": {"_target_": "timm", "model_name": "resnet18", "pretrained": False},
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
