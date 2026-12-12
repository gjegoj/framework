"""One shared encoder trained and reloaded on local images."""

from collections.abc import Callable
from pathlib import Path

import lightning
import pandas as pd
import pytest
import torch
import yaml

from mlfw.config import ExperimentConfig, load_config
from mlfw.models import ImageModel
from mlfw.pipeline import run_experiment
from mlfw.pipeline.build import build_experiment

pytestmark = pytest.mark.e2e


def _training_config(path: Path, layout: str) -> ExperimentConfig:
    raw = yaml.safe_load(path.read_text())
    data = raw["data"]
    if layout == "views":
        for transform in raw["transforms"].values():
            transform["views"] = 2
        task = {
            "_target_": "contrastive",
            "embedding_dim": 8,
            "head": {"_target_": "mlp", "source": "pooled", "hidden_features": 16},
            "loss": {"_target_": "info_nce", "temperature": 0.5, "learnable_temperature": True},
        }
    else:
        frame = pd.read_csv(data["source"]["path"])
        frame = frame.groupby("split").head(5).copy()
        names = ["reference", "other", "match"] if layout == "triplet" else ["left", "right"]
        paths = frame.groupby("split")["path"]
        for offset, name in enumerate(names):
            frame[name] = paths.shift(offset).fillna(paths.shift(offset - 5))
        frame.to_csv(data["source"]["path"], index=False)
        data["inputs"] = {name: dict(data["inputs"]["image"], column=name) for name in reversed(names)}
        data["loader"]["drop_last"] = True
        raw["model"]["inputs"] = names
        if layout == "triplet":
            task = {
                "_target_": "contrastive",
                "embedding_dim": 4,
                "loss": {
                    "_target_": "triplet_margin",
                    "margin": 10.0,
                    "distance_function": {"_target_": "torch.nn.PairwiseDistance", "eps": 0.0},
                },
            }
        else:
            task = {
                "_target_": "ranking",
                "target_encoder": raw["tasks"]["shade"]["target_encoder"],
                "head": {"_target_": "linear", "bias": False},
                "loss": {"_target_": "ranknet"},
            }
    raw["tasks"] = {"compare": task}
    raw["training"]["optimizer"]["lr"] = 1e-5
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return load_config(path)


@pytest.mark.parametrize("layout", ["views", "triplet", "ranking"])
def test_grouped_training_and_transfer(classification_config: Callable[[], Path], layout: str) -> None:
    path = classification_config()
    downstream = load_config(path)
    config = _training_config(path, layout)
    lightning.seed_everything(config.run.seed)
    built = build_experiment(config)
    model = built.training_module.model
    assert isinstance(model, ImageModel)
    initial = model.get_parameter("encoder.conv1.weight").detach().clone()
    result = run_experiment(config)
    assert result.best_checkpoint is not None
    state = torch.load(result.best_checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    assert not torch.equal(initial, state["model.encoder.conv1.weight"])
    for stage in ("train", "val", "test"):
        assert result.metrics[f"{stage}/compare/loss"] == result.metrics[f"{stage}/loss"]
        assert 0.0 < result.metrics[f"{stage}/loss"] < float("inf")

    if layout == "views":
        assert "tasks.compare.loss.log_scale" in state
        downstream.model = downstream.model.model_copy(update={"checkpoint_path": result.best_checkpoint})
        classifier = build_experiment(downstream).training_module.model.eval()
        for name, value in classifier.get_submodule("encoder").state_dict().items():
            torch.testing.assert_close(value, state[f"model.encoder.{name}"], rtol=0, atol=0)
        assert classifier({"image": torch.ones(2, 3, 16, 16)}).outputs["shade"].shape == (2, 2)
        return

    model.load_state_dict({k.removeprefix("model."): v for k, v in state.items() if k.startswith("model.")})
    model.eval()
    batches = list(built.data.val_dataloader())
    assert [len(batch) for batch in batches] == [4, 1]
    with torch.no_grad():
        grouped = torch.cat([model(batch.inputs).outputs["compare"] for batch in batches])
        if layout == "triplet":
            anchor, positive, negative = grouped.unbind(dim=1)
            terms = (10 + (anchor - positive).norm(dim=1) - (anchor - negative).norm(dim=1)).relu()
        else:
            left, right = grouped.squeeze(-1).unbind(dim=1)
            preferences = torch.cat([batch.targets["compare"] for batch in batches])
            terms = torch.nn.functional.softplus((1 - 2 * preferences) * (left - right))
            model.resolve_inputs(built.data.dataset_info.inputs, "left")
            single = torch.cat([model(batch.inputs).outputs["compare"] for batch in batches])
            torch.testing.assert_close(single, grouped[:, 0])
        assert result.metrics["val/loss"] == pytest.approx(terms.mean().item(), rel=1e-5)
