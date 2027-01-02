"""Grouped experiments through the public composition root."""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any, Self
from unittest.mock import patch

import pandas as pd
import pytest
import torch
import yaml
from PIL import Image
from torch import Tensor, nn
from torch.utils.data import Sampler

from mlfw.config import ExperimentConfig, format_config_yaml, load_config
from mlfw.core import (
    Batch,
    Category,
    ComponentCatalog,
    ConfigError,
    DataError,
    ImageTransformPipeline,
    Layout,
    ModelError,
    ModelOutput,
    Sample,
    Stage,
    TargetEncoder,
    TargetInfo,
    TensorInfo,
)
from mlfw.data import TrainSampler
from mlfw.losses import InfoNCELoss, NTXentLoss, RankNetLoss, TripletMarginLoss
from mlfw.models import ImageModel
from mlfw.pipeline import load_builtin_packages
from mlfw.pipeline.build import build_experiment
from mlfw.tasks import ContrastiveTask, MetricInputs, RankingTask, Task, TaskResult
from unit.tasks.test_contrastive import PairMSE
from unit.tasks.test_ranking import OrderedMarginLoss


class PixelModel(ImageModel):
    feature_info: Mapping[str, TensorInfo] = {"pooled": TensorInfo(Layout.GLOBAL, 1)}

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Identity()
        self.calls = 0

    def encode_images(self, images: Tensor) -> dict[str, Tensor]:
        self.calls += 1
        return {"pooled": self.encoder(images[:, :1, 0, 0])}


class PreferenceEncoder(TargetEncoder):
    def __init__(self, name: str) -> None:
        self.name = name

    def fit(self, train_frame: pd.DataFrame) -> TargetInfo:
        return TargetInfo(name=self.name, classes=("b", "a"))

    def load(self, row: Mapping[str, Any]) -> Any:
        return row["winner"]

    def encode(self, value: Any) -> Tensor:
        return torch.tensor(int(value == "a"))


@dataclass(frozen=True)
class CropImages(ImageTransformPipeline):
    inputs: tuple[str, ...] | None = None

    def resolve_targets(
        self,
        image_inputs: Sequence[str],
        masks_by_image: Mapping[str, Sequence[str]] | None = None,
        aux_masks_by_image: Mapping[str, Sequence[str]] | None = None,
    ) -> Self:
        return replace(self, inputs=tuple(self.inputs or image_inputs))

    def __call__(self, sample: Sample) -> Sample:
        assert self.inputs is not None
        images = dict(sample.inputs)
        for key in self.inputs:
            images[key] = torch.from_numpy(images[key][:2, :3]).permute(2, 0, 1).float()
        return replace(sample, inputs=images)


class Unsized(TrainSampler):
    def build(self, train_frame: pd.DataFrame) -> Sampler[int]:
        class Draws(Sampler[int]):
            def __iter__(self) -> Iterator[int]:
                raise AssertionError("Assembly must not iterate a sampler.")

        return Draws()


def _config(tmp_path: Path, layout: str = "views", *, val_size: int = 4) -> dict[str, Any]:
    names = {"views": ["photo"], "triplet": ["x", "y", "z"], "ranking": ["x", "y"]}[layout]
    stages = ["train"] * 5 + ["val"] * val_size
    rows = []
    for i, stage in enumerate(stages):
        row = {"split": stage, "winner": "a" if i % 2 else "b"}
        for k, name in enumerate(names):
            path = tmp_path / f"{name}{i}.png"
            value = i * 3 + k + 1
            Image.new("RGB", (3 + k, 3 + k), color=(value,) * 3).save(path)
            row[name] = str(path)
        rows.append(row)
    path = tmp_path / "table.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    transform = {
        "_target_": "albumentations",
        "views": 2 if layout == "views" else 1,
        "is_check_shapes": False,
        "steps": [
            {"_target_": "Resize", "height": 3, "width": 3},
            {"_target_": "ToFloat", "max_value": 1.0},
            {"_target_": "ToTensorV2"},
        ],
    }
    model: dict[str, Any] = {"_target_": f"{__name__}.PixelModel"}
    if layout != "views":
        model["inputs"] = names
    task: dict[str, Any] = {
        "_target_": "contrastive",
        "embedding_dim": 2,
        "loss": {"_target_": "nt_xent", "temperature": 1.0},
    }
    if layout == "triplet":
        task.update(
            embedding_dim=1,
            loss={
                "_target_": "triplet_margin",
                "distance_function": {"_target_": "torch.nn.PairwiseDistance", "eps": 0.0},
            },
        )
    elif layout == "ranking":
        task = {
            "_target_": "ranking",
            "target_encoder": {"_target_": "label", "column": "winner", "classes": ["b", "a"]},
            "loss": {"_target_": "margin_ranking", "margin": 1.0},
        }
    return {
        "run": {"name": f"grouped-{layout}"},
        "data": {
            "source": {"_target_": "table", "path": str(path)},
            "split": {"_target_": "column", "column": "split"},
            "inputs": {name: {"_target_": "image", "column": name} for name in reversed(names)},
            "loader": {"batch_size": 4, "drop_last": True, "num_workers": 0},
        },
        "transforms": {"train": transform, "val": dict(transform)},
        "model": model,
        "tasks": {"score": task},
        "training": {"optimizer": {"_target_": "SGD", "lr": 0.01}},
    }


@pytest.mark.parametrize("layout", ["triplet", "ranking"])
def test_ordered_groups_restore_rows_and_keep_the_final_validation_batch(tmp_path: Path, layout: str) -> None:
    raw = _config(tmp_path, layout, val_size=5)
    raw["model"]["features"] = {"early": "encoder"}
    raw["tasks"]["score"]["head"] = {"_target_": "linear", "source": "early", "bias": False}
    built = build_experiment(ExperimentConfig.model_validate(raw))
    model = built.training_module.model
    assert isinstance(model, PixelModel) and model.calls == 1
    nn.init.ones_(model.get_parameter("heads.score.fc.weight"))
    assert [len(batch) for batch in built.data.train_dataloader()] == [4]
    batches = list(built.data.val_dataloader())
    assert [len(batch) for batch in batches] == [4, 1]
    batch = batches[0]
    assert batch.meta["index"] == [0, 1, 2, 3]
    batch.inputs["y"].requires_grad_()
    prediction = model(batch.inputs)
    assert model.calls == 2
    expected = torch.arange(16.0, 28.0).reshape(4, 3)[:, : len(raw["model"]["inputs"])]
    torch.testing.assert_close(prediction.outputs["score"], expected.unsqueeze(-1))
    torch.testing.assert_close(prediction.features["early"], expected.reshape(-1, 1))
    task = built.training_module.tasks["score"]
    if isinstance(task, ContrastiveTask):
        assert not batch.targets
        assert isinstance(task.loss, TripletMarginLoss)
        assert isinstance(task.loss.distance_function, nn.PairwiseDistance)
        assert task.loss.distance_function.eps == 0.0
        task.set_loss(TripletMarginLoss())
        with pytest.raises(ConfigError, match="two"):
            task.set_loss(InfoNCELoss(1.0))
    else:
        assert isinstance(task, RankingTask)
        torch.testing.assert_close(batch.targets["score"], torch.tensor([1, 0, 1, 0]))
        loss = task.compute_loss(prediction, batch, Stage.VAL).loss
        assert loss.item() == 1.0
        loss.backward()
        # The second and fourth pairs already satisfy the margin.
        torch.testing.assert_close(batch.inputs["y"].grad[:, 0, 0, 0], torch.tensor([0.25, 0.0, 0.25, 0.0]))
        task.set_loss(RankNetLoss())
    assert task.compute_loss(model(batches[1].inputs), batches[1], Stage.VAL).loss.isfinite()


@pytest.mark.parametrize(
    ("loss", "gradient"),
    [({"_target_": "ranknet"}, 0.25), ({"_target_": "margin_ranking", "margin": 1.0}, 0.5)],
)
def test_pairwise_gradients_favor_the_csv_winner(tmp_path: Path, loss: dict[str, Any], gradient: float) -> None:
    raw = _config(tmp_path, "ranking", val_size=2)
    inputs = raw["data"]["inputs"]
    raw["data"]["inputs"] = {"b": inputs["y"], "a": inputs["x"]}
    raw["model"]["inputs"] = ["a", "b"]
    raw["tasks"]["score"]["target_encoder"]["classes"] = {1: "a", 0: "b"}
    raw["tasks"]["score"]["loss"] = loss
    path = tmp_path / "ranking.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    built = build_experiment(load_config(path))
    batch = next(iter(built.data.val_dataloader()))
    task = built.training_module.tasks["score"]
    assert isinstance(task, RankingTask)
    model = built.training_module.model
    nn.init.ones_(model.get_parameter("heads.score.fc.weight"))
    images = {name: torch.zeros_like(image, requires_grad=True) for name, image in batch.inputs.items()}
    task.compute_loss(model(images), batch, Stage.TRAIN).loss.backward()

    # The first validation row favors a (first input), the next favors b (second).
    for name, expected in (("a", [-gradient, gradient]), ("b", [gradient, -gradient])):
        grad = images[name].grad
        assert grad is not None
        torch.testing.assert_close(grad[:, 0, 0, 0], torch.tensor(expected))


def test_views_from_catalog_keep_pair_order_and_recheck_replacements(tmp_path: Path) -> None:
    class Appearance(ContrastiveTask):
        pass

    catalog = load_builtin_packages(ComponentCatalog())
    catalog.registry(Category.TASKS).register("appearance")(Appearance)
    raw = _config(tmp_path)
    raw["tasks"]["score"].update(_target_="appearance", loss={"_target_": f"{PairMSE.__module__}.PairMSE"})
    built = build_experiment(ExperimentConfig.model_validate(raw), catalog=catalog)
    batch = next(iter(built.data.val_dataloader()))
    assert not batch.targets
    output = built.training_module.model(batch.inputs)
    torch.testing.assert_close(
        output.features["embedding"].flatten(), torch.tensor([16.0, 16.0, 19.0, 19.0, 22.0, 22.0, 25.0, 25.0])
    )
    task = built.training_module.tasks["score"]
    assert isinstance(task, Appearance)
    assert task.compute_loss(output, batch, Stage.VAL).loss.item() == 0.0
    task.set_loss(NTXentLoss(1.0))
    original = InfoNCELoss(1.0, learnable_temperature=True)
    task.set_loss(original)
    with pytest.raises(ConfigError, match="three named"):
        task.set_loss(TripletMarginLoss())
    assert task.loss is original
    assert "tasks.score.loss.log_scale" in built.training_module.state_dict()
    with pytest.raises(ModelError):
        task.compute_loss(ModelOutput(outputs={"score": torch.ones(4, 3, 2)}), batch, Stage.VAL)


class EnergyTask(Task):
    def resolve_inputs(self, *, group_size: int, named: bool) -> None:
        assert not named
        self.views = group_size

    @property
    def output_info(self) -> TensorInfo:
        return TensorInfo(Layout.GLOBAL, 1)

    def compute_loss(self, model_output: ModelOutput, batch: Batch, stage: Stage) -> TaskResult:
        scores = model_output.outputs[self.name]
        return self.apply_loss(scores, torch.zeros_like(scores))

    def predict(self, output: Tensor) -> Tensor:
        return output


@pytest.mark.parametrize("views", [1, 2])
def test_project_task_can_accept_views_without_an_encoder(tmp_path: Path, views: int) -> None:
    catalog = load_builtin_packages(ComponentCatalog())
    catalog.registry(Category.TASKS).register("energy")(EnergyTask)
    raw = _config(tmp_path)
    for transform in raw["transforms"].values():
        transform["views"] = views
    raw["tasks"]["score"] = {
        "_target_": "energy",
        "head": {"_target_": "linear", "bias": False},
        "loss": {"_target_": "torch.nn.MSELoss"},
    }
    loss = raw["tasks"]["score"].pop("loss")
    with pytest.raises(ConfigError, match=r"score.*loss"):
        build_experiment(ExperimentConfig.model_validate(raw), catalog=catalog)
    raw["tasks"]["score"]["loss"] = loss
    built = build_experiment(ExperimentConfig.model_validate(raw), catalog=catalog)
    model = built.training_module.model
    nn.init.ones_(model.get_parameter("heads.score.fc.weight"))
    task = built.training_module.tasks["score"]
    assert isinstance(task, EnergyTask)
    assert task.views == views
    assert task.name == "score"
    assert task.target_info == TargetInfo("score", has_target=False)
    assert built.data.dataset_info.targets == {}
    batch = next(iter(built.data.val_dataloader()))
    assert task.compute_loss(model(batch.inputs), batch, Stage.VAL).loss.item() == 431.5


def test_targetless_task_overriding_public_metric_inputs_passes_validation() -> None:
    class PublicMetricOverrideTask(EnergyTask):
        def metric_inputs(
            self,
            model_output: ModelOutput,
            batch: Batch,
            stage: Stage,
            *,
            view: str | None = None,
        ) -> MetricInputs | None:
            del stage, view
            scores = self._require_output(model_output, batch)
            return MetricInputs(scores, torch.zeros_like(scores))

    task = PublicMetricOverrideTask(TargetInfo("score", has_target=False))
    task.validate_metric_view(None)


@pytest.mark.parametrize("derive_target", [False, True])
def test_metrics_without_an_encoder_require_a_task_supplied_reference(tmp_path: Path, derive_target: bool) -> None:
    class ZeroReferenceTask(EnergyTask):
        def _metric_inputs(
            self, model_output: ModelOutput, batch: Batch, stage: Stage, *, view: str | None
        ) -> MetricInputs:
            scores = self._require_output(model_output, batch)
            return MetricInputs(scores, torch.zeros_like(scores))

    catalog = load_builtin_packages(ComponentCatalog())
    catalog.registry(Category.TASKS).register("energy")(ZeroReferenceTask if derive_target else EnergyTask)
    raw = _config(tmp_path)
    for transform in raw["transforms"].values():
        transform["views"] = 1
    raw["tasks"]["score"] = {
        "_target_": "energy",
        "head": {"_target_": "linear", "bias": False},
        "loss": {"_target_": "torch.nn.MSELoss"},
        "metrics": {"mae": {"_target_": "MeanAbsoluteError"}},
    }
    config = ExperimentConfig.model_validate(raw)
    if not derive_target:
        with pytest.raises(ConfigError, match=r"score.*target_encoder.*_metric_inputs"):
            build_experiment(config, catalog=catalog)
        return

    built = build_experiment(config, catalog=catalog)
    module = built.training_module
    nn.init.ones_(module.model.get_parameter("heads.score.fc.weight"))
    batch = next(iter(built.data.val_dataloader()))
    assert not batch.targets
    with patch.object(module, "log") as log:
        module.validation_step(batch, 0)
        module.on_validation_epoch_end()
    logged = {call.args[0]: call.args[1].item() for call in log.call_args_list}
    assert logged["val/score/loss"] == 431.5
    assert logged["val/score/mae"] == 20.5


def test_factory_cannot_change_the_name_from_config(tmp_path: Path) -> None:
    def appearance(target_info: TargetInfo, embedding_dim: int) -> ContrastiveTask:
        return ContrastiveTask(TargetInfo("wrong", has_target=False), embedding_dim)

    catalog = load_builtin_packages(ComponentCatalog())
    catalog.registry(Category.TASKS).register("appearance")(appearance)
    raw = _config(tmp_path)
    raw["tasks"]["score"]["_target_"] = "appearance"
    with pytest.raises(ConfigError, match=r"score.*wrong"):
        build_experiment(ExperimentConfig.model_validate(raw), catalog=catalog)


@pytest.mark.parametrize("weight", [0.0, 0.25])
def test_task_factory_cannot_discard_the_configured_weight(tmp_path: Path, weight: float) -> None:
    def appearance(target_info: TargetInfo, embedding_dim: int) -> ContrastiveTask:
        return ContrastiveTask(target_info, embedding_dim)

    catalog = load_builtin_packages(ComponentCatalog())
    catalog.registry(Category.TASKS).register("appearance")(appearance)
    raw = _config(tmp_path)
    raw["tasks"]["score"].update(_target_="appearance", weight=weight)
    with pytest.raises(ConfigError, match=r"score.*weight"):
        build_experiment(ExperimentConfig.model_validate(raw), catalog=catalog)


def test_task_factory_cannot_silently_discard_an_encoder(tmp_path: Path) -> None:
    def appearance(target_info: TargetInfo, embedding_dim: int) -> ContrastiveTask:
        return ContrastiveTask(TargetInfo(target_info.name, has_target=False), embedding_dim)

    catalog = load_builtin_packages(ComponentCatalog())
    catalog.registry(Category.TASKS).register("appearance")(appearance)
    raw = _config(tmp_path)
    raw["tasks"]["score"].update(
        _target_="appearance", target_encoder={"_target_": "label", "column": "winner", "classes": ["b", "a"]}
    )
    with pytest.raises(ConfigError, match="target_encoder"):
        build_experiment(ExperimentConfig.model_validate(raw), catalog=catalog)


def test_targetless_task_can_inject_its_own_loss_kwargs(tmp_path: Path) -> None:
    class Appearance(ContrastiveTask):
        def loss_kwargs(self) -> dict[str, Any]:
            assert self.target_info == TargetInfo("score", has_target=False)
            return {"embedding_dim": self.embedding_dim}

    def pair_loss(embedding_dim: int) -> PairMSE:
        assert embedding_dim == 2
        return PairMSE()

    catalog = load_builtin_packages(ComponentCatalog())
    catalog.registry(Category.TASKS).register("appearance")(Appearance)
    catalog.registry(Category.LOSSES).register("pair_loss")(pair_loss)
    raw = _config(tmp_path)
    raw["tasks"]["score"].update(_target_="appearance", loss={"_target_": "pair_loss"})
    built = build_experiment(ExperimentConfig.model_validate(raw), catalog=catalog)
    assert isinstance(built.training_module.tasks["score"].loss, PairMSE)


@pytest.mark.parametrize("layout", ["views", "ranking"])
def test_task_factories_use_the_same_input_order_and_loss_checks_as_classes(tmp_path: Path, layout: str) -> None:
    def appearance(target_info: TargetInfo, embedding_dim: int, weight: float) -> ContrastiveTask:
        return ContrastiveTask(target_info, embedding_dim, weight=weight)

    catalog = load_builtin_packages(ComponentCatalog())
    catalog.registry(Category.TASKS).register("custom")(appearance if layout == "views" else partial(RankingTask))
    raw = _config(tmp_path, layout)
    raw["tasks"]["score"].update(_target_="custom", weight=0.25)
    built = build_experiment(ExperimentConfig.model_validate(raw), catalog=catalog)
    task = built.training_module.tasks["score"]
    assert task.weight == 0.25
    assert task.name == "score"
    batch = next(iter(built.data.val_dataloader()))
    output = built.training_module.model(batch.inputs)
    expected = [16.0, 16.0] if layout == "views" else [16.0, 17.0]
    torch.testing.assert_close(output.features["embedding"][:2, 0], torch.tensor(expected))
    if layout == "views":
        assert isinstance(task, ContrastiveTask)
        with pytest.raises(ConfigError, match="three named"):
            task.set_loss(TripletMarginLoss())
    else:
        assert isinstance(task, RankingTask)
        assert task.target_info is built.data.dataset_info.targets["score"]
        with pytest.raises(ConfigError, match="ordered scores without a target"):
            task.set_loss(OrderedMarginLoss())


def test_ordered_project_ranking_without_an_encoder(tmp_path: Path) -> None:
    raw = _config(tmp_path, "triplet")
    raw["model"]["inputs"] = ["z", "y", "x"]
    raw["tasks"]["score"] = {
        "_target_": "ranking",
        "loss": {"_target_": f"{OrderedMarginLoss.__module__}.OrderedMarginLoss"},
    }
    built = build_experiment(ExperimentConfig.model_validate(raw))
    batch = next(iter(built.data.val_dataloader()))
    assert not batch.targets
    model = built.training_module.model
    nn.init.ones_(model.get_parameter("heads.score.fc.weight"))
    nn.init.zeros_(model.get_parameter("heads.score.fc.bias"))
    outputs = model(batch.inputs)
    torch.testing.assert_close(outputs.outputs["score"][0, :, 0], torch.tensor([18.0, 17.0, 16.0]))
    task = built.training_module.tasks["score"]
    assert isinstance(task, RankingTask)
    assert task.compute_loss(outputs, batch, Stage.VAL).loss.item() == 0.0
    with pytest.raises(ConfigError, match="two"):
        task.set_loss(RankNetLoss())


@pytest.mark.parametrize("name", ["nt_xent", "info_nce"])
@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_singleton_tail_blocks_only_in_batch_negatives(tmp_path: Path, name: str, split: str) -> None:
    raw = _config(tmp_path, val_size=5 if split == "val" else 4)
    if split == "train":
        raw["data"]["loader"]["drop_last"] = False
    if split == "test":
        path = raw["data"]["source"]["path"]
        df = pd.read_csv(path)
        df.loc[df.index[-1], "split"] = "test"
        df.to_csv(path, index=False)
        raw["transforms"]["test"] = raw["transforms"]["val"]
    task = raw["tasks"]["score"]
    task["loss"]["_target_"] = name
    with pytest.raises(ConfigError, match=split):
        build_experiment(ExperimentConfig.model_validate(raw))
    task["loss"] = {"_target_": f"{PairMSE.__module__}.PairMSE"}
    built = build_experiment(ExperimentConfig.model_validate(raw))
    grouped = built.training_module.tasks["score"]
    assert isinstance(grouped, ContrastiveTask)
    assert isinstance(grouped.loss, PairMSE)


def test_replacing_loss_checks_local_layout_and_rebuilding_checks_sampling(tmp_path: Path) -> None:
    raw = _config(tmp_path, val_size=5)
    raw["tasks"]["score"]["loss"] = {"_target_": f"{PairMSE.__module__}.PairMSE"}
    built = build_experiment(ExperimentConfig.model_validate(raw))
    task = built.training_module.tasks["score"]
    assert isinstance(task, ContrastiveTask)
    task.set_loss(InfoNCELoss(1.0))
    with pytest.raises(ConfigError, match="three named"):
        task.set_loss(TripletMarginLoss())
    assert isinstance(task.loss, InfoNCELoss)
    last = list(built.data.val_dataloader())[-1]
    with pytest.raises(DataError, match="at least 2 samples"):
        task.compute_loss(built.training_module.model(last.inputs), last, Stage.VAL)
    raw["tasks"]["score"]["loss"] = {"_target_": "info_nce", "temperature": 1.0}
    with pytest.raises(ConfigError, match="val"):
        build_experiment(ExperimentConfig.model_validate(raw))


@pytest.mark.parametrize("layout", ["views", "triplet", "ranking"])
@pytest.mark.parametrize("sized", [True, False])
def test_sampling_uses_draw_count_only_when_available(tmp_path: Path, layout: str, sized: bool) -> None:
    raw = _config(tmp_path, layout)
    loader = raw["data"]["loader"]
    loader["sampler"] = (
        {"_target_": "weighted", "column": "winner", "num_samples": 3} if sized else {"_target_": f"{__name__}.Unsized"}
    )
    if layout == "views":
        loader["drop_last"] = False
        for loss in ("nt_xent", "info_nce"):
            raw["tasks"]["score"]["loss"]["_target_"] = loss
            with pytest.raises(ConfigError, match="sampler"):
                build_experiment(ExperimentConfig.model_validate(raw))
        raw["tasks"]["score"]["loss"] = {"_target_": f"{PairMSE.__module__}.PairMSE"}
        loader["batch_size"] = 1
    elif sized:
        with pytest.raises(ConfigError, match="empty"):
            build_experiment(ExperimentConfig.model_validate(raw))
        loader["drop_last"] = False
    build_experiment(ExperimentConfig.model_validate(raw))


@pytest.mark.parametrize(
    ("layout", "options", "match"),
    [
        ("views", {"loss": None}, "loss"),
        ("ranking", {"loss": None}, "loss"),
        ("ranking", {"target_encoder": None}, "target"),
        ("views", {"metrics": {"error": {"_target_": "MeanSquaredError"}}}, "metrics"),
        ("views", {"embeddings_per_sample": 2}, "embeddings_per_sample"),
        ("ranking", {"embedding_dim": 2}, "embedding_dim"),
        ("triplet", {"loss": {"_target_": "triplet_margin", "margin": 0}}, "score.*margin"),
        (
            "views",
            {"target_encoder": {"_target_": "label", "column": "winner", "classes": ["b", "a"]}},
            "target_encoder",
        ),
    ],
)
def test_incompatible_task_options(tmp_path: Path, layout: str, options: dict[str, Any], match: str) -> None:
    raw = _config(tmp_path, layout)
    raw["tasks"]["score"].update(options)
    with pytest.raises(ConfigError, match=match):
        build_experiment(ExperimentConfig.model_validate(raw))


@pytest.mark.parametrize("names", [None, "x", ["x"], ["x", "y"], ["x", "y", "missing"]])
def test_named_route_must_cover_all_inputs(tmp_path: Path, names: str | list[str] | None) -> None:
    raw = _config(tmp_path, "triplet")
    raw["model"]["inputs"] = names
    with pytest.raises(ConfigError, match=r"model\.inputs"):
        build_experiment(ExperimentConfig.model_validate(raw))


@pytest.mark.parametrize(
    ("layout", "change", "match"),
    [
        ("views", "mismatch", "val"),
        ("views", "uncovered", "val"),
        ("views", "extra_transform", "train"),
        ("views", "three_crops", "three named"),
        ("views", "too_many_views", "two"),
        ("triplet", "uncovered", "val"),
        ("ranking", "repeated", "named"),
        ("ranking", "three_scores", "two"),
    ],
)
def test_incompatible_input_groups(tmp_path: Path, layout: str, change: str, match: str) -> None:
    raw = _config(tmp_path, layout)
    transforms = raw["transforms"]
    match change:
        case "mismatch":
            transforms["val"]["views"] = 3
        case "uncovered":
            if layout == "views":
                del transforms["val"]
            else:
                transforms["val"]["inputs"] = ["x", "y"]
        case "extra_transform":
            transforms["train"] = [transforms["train"]] * 2
        case "three_crops" | "too_many_views":
            for transform in transforms.values():
                transform["views"] = 3
            if change == "three_crops":
                raw["tasks"]["score"]["loss"] = {"_target_": "triplet_margin"}
        case "repeated":
            del raw["model"]["inputs"]
            del raw["data"]["inputs"]["y"]
            for transform in transforms.values():
                transform["views"] = 2
        case "three_scores":
            raw["data"]["inputs"]["z"] = raw["data"]["inputs"]["y"]
            raw["model"]["inputs"].append("z")
        case _:
            raise AssertionError(change)
    with pytest.raises(ConfigError, match=match):
        build_experiment(ExperimentConfig.model_validate(raw))


@pytest.mark.parametrize(
    ("layout", "change", "match"),
    [
        ("views", "ordinary", "views"),
        ("ranking", "ordinary", r"model\.inputs"),
        ("views", "multiple", "one task"),
        ("views", "aux", "aux"),
        ("views", "tabular", "image"),
        ("ranking", "tabular", "image inputs only"),
        ("views", "projection", "embedding"),
        ("views", "small", "batch_size"),
        ("views", "cap", "empty"),
        ("ranking", "wrong_model", "ImageModel"),
    ],
)
def test_grouped_experiment_boundaries(tmp_path: Path, layout: str, change: str, match: str) -> None:
    raw = _config(tmp_path, layout)
    label = {"_target_": "label", "column": "winner", "classes": ["b", "a"]}
    match change:
        case "ordinary" | "multiple":
            key = "score" if change == "ordinary" else "other"
            raw["tasks"][key] = {"_target_": "classification", "target_encoder": label}
        case "aux":
            raw["data"]["aux"] = {"v": {"_target_": "raw", "column": "winner"}}
        case "tabular":
            raw["data"]["inputs"]["v"] = {"_target_": "raw", "column": "winner"}
        case "projection":
            raw["model"]["projection"] = {"_target_": "linear", "out_features": 8}
            raw["tasks"]["score"]["head"] = {"_target_": "linear", "source": "pooled"}
        case "small":
            raw["data"]["loader"]["batch_size"] = 1
        case "cap":
            raw["data"]["max_samples"] = 3
        case "wrong_model":
            raw["model"]["_target_"] = "unit.pipeline.test_build.VectorModel"
        case _:
            raise AssertionError(change)
    with pytest.raises(ConfigError, match=match):
        build_experiment(ExperimentConfig.model_validate(raw))


def test_custom_preference_encoder_and_split_transform_coverage(tmp_path: Path) -> None:
    raw = _config(tmp_path, "ranking")
    raw["tasks"]["score"]["target_encoder"] = {"_target_": f"{__name__}.PreferenceEncoder"}
    for split, transform in raw["transforms"].items():
        raw["transforms"][split] = [dict(transform, inputs=name) for name in ("x", "y")]
    built = build_experiment(ExperimentConfig.model_validate(raw))
    batch = next(iter(built.data.val_dataloader()))
    torch.testing.assert_close(batch.targets["score"], torch.tensor([1, 0, 1, 0]))


@pytest.mark.parametrize("layout", ["ranking", "triplet"])
def test_project_image_pipeline_preserves_model_input_order(tmp_path: Path, layout: str) -> None:
    raw = _config(tmp_path, layout)
    raw["transforms"] = {split: {"_target_": f"{__name__}.CropImages"} for split in ("train", "val")}
    built = build_experiment(ExperimentConfig.model_validate(raw))
    batch = next(iter(built.data.val_dataloader()))
    model = built.training_module.model
    expected = torch.arange(16.0, 28.0).reshape(4, 3)[:, : len(raw["model"]["inputs"])]
    for key in raw["model"]["inputs"]:
        assert batch.inputs[key].shape == (4, 3, 2, 3)
    torch.testing.assert_close(model(batch.inputs).features["embedding"], expected.reshape(-1, 1))


def test_project_image_pipeline_reports_missing_and_unknown_inputs_at_assembly(tmp_path: Path) -> None:
    raw = _config(tmp_path, "ranking")
    raw["transforms"]["val"] = {"_target_": f"{__name__}.CropImages", "inputs": ["x", "typo"]}
    with pytest.raises(ConfigError, match=r"transforms\.val.*missing.*'y'.*unknown.*'typo'"):
        build_experiment(ExperimentConfig.model_validate(raw))


@pytest.mark.parametrize("invalid", [float("inf"), 1.1])
def test_probabilities_are_checked_by_the_encoder(tmp_path: Path, invalid: float) -> None:
    raw = _config(tmp_path, "ranking")
    raw["tasks"]["score"].update(
        target_encoder={"_target_": "continuous", "column": "q", "value_range": [0.0, 1.0]},
        loss={"_target_": "ranknet"},
    )
    path = raw["data"]["source"]["path"]
    df = pd.read_csv(path)
    df["q"] = invalid
    df.to_csv(path, index=False)
    with pytest.raises(DataError):
        build_experiment(ExperimentConfig.model_validate(raw))


def test_named_images_require_tensor_conversion_before_collation(tmp_path: Path) -> None:
    raw = _config(tmp_path, "ranking")
    raw["transforms"]["val"]["steps"] = raw["transforms"]["val"]["steps"][:-1]
    built = build_experiment(ExperimentConfig.model_validate(raw))
    with pytest.raises(DataError, match=r"'y'.*ToTensorV2"):
        next(iter(built.data.val_dataloader()))


def test_named_contrastive_pairs_use_explicit_roles_and_restore_after_failed_routing(tmp_path: Path) -> None:
    raw = _config(tmp_path, "ranking")
    raw["tasks"]["score"] = {
        "_target_": "contrastive",
        "embedding_dim": 2,
        "loss": {"_target_": "info_nce", "temperature": 1.0},
    }
    built = build_experiment(ExperimentConfig.model_validate(raw))
    task = built.training_module.tasks["score"]
    assert isinstance(task, ContrastiveTask)
    with pytest.raises(ConfigError, match="two"):
        task.resolve_inputs(group_size=3, named=True)
    with pytest.raises(ConfigError, match="three"):
        task.set_loss(TripletMarginLoss())
    batch = next(iter(built.data.val_dataloader()))
    output = built.training_module.model(batch.inputs)
    assert task.compute_loss(output, batch, Stage.VAL).loss.isfinite()


def test_invalid_embedding_dim_does_not_suggest_a_target_encoder(tmp_path: Path) -> None:
    raw = _config(tmp_path)
    raw["tasks"]["score"]["embedding_dim"] = 0
    with pytest.raises(ConfigError, match=r"score.*embedding_dim") as error:
        build_experiment(ExperimentConfig.model_validate(raw))
    assert "target_encoder" not in str(error.value)


def test_single_image_classification_still_requires_an_encoder(tmp_path: Path) -> None:
    raw = _config(tmp_path)
    for transform in raw["transforms"].values():
        transform["views"] = 1
    raw["tasks"]["score"] = {"_target_": "classification"}
    with pytest.raises(ConfigError, match="target_encoder"):
        build_experiment(ExperimentConfig.model_validate(raw))


def test_ordinary_task_without_encoder_cannot_use_repeated_views(tmp_path: Path) -> None:
    raw = _config(tmp_path)
    raw["tasks"]["score"] = {"_target_": "classification"}
    with pytest.raises(ConfigError, match="target_encoder"):
        build_experiment(ExperimentConfig.model_validate(raw))


def test_ranking_requires_named_inputs_even_with_a_valid_preference(tmp_path: Path) -> None:
    raw = _config(tmp_path, "ranking")
    del raw["model"]["inputs"]
    del raw["data"]["inputs"]["y"]
    with pytest.raises(ConfigError, match=r"model\.inputs"):
        build_experiment(ExperimentConfig.model_validate(raw))


@pytest.mark.parametrize("inputs", [None, "photo", ["photo"]])
def test_view_pipeline_decodes_each_image_once_and_runs_one_encoder_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, inputs: str | list[str] | None
) -> None:
    from mlfw.data import ImageEncoder

    raw = _config(tmp_path, val_size=2)
    raw["model"]["inputs"] = inputs
    raw["transforms"]["val"]["steps"].insert(0, {"_target_": "unit.transforms.test_albumentations._make_counter_add"})
    loaded = []
    original = ImageEncoder.load

    def counted(self: ImageEncoder, row: Mapping[str, Any]) -> Any:
        loaded.append(row["photo"])
        return original(self, row)

    monkeypatch.setattr(ImageEncoder, "load", counted)
    built = build_experiment(ExperimentConfig.model_validate(raw))
    batch = next(iter(built.data.val_dataloader()))
    assert loaded == [str(tmp_path / "photo5.png"), str(tmp_path / "photo6.png")]
    assert batch.meta["index"] == [0, 1]
    model = built.training_module.model
    output = model(batch.inputs)
    assert isinstance(model, PixelModel) and model.calls == 1
    torch.testing.assert_close(output.features["embedding"].flatten(), torch.tensor([17.0, 18.0, 22.0, 23.0]))


def test_inherited_config_uses_explicit_named_order(tmp_path: Path) -> None:
    config = ExperimentConfig.model_validate(_config(tmp_path, "triplet"))
    (tmp_path / "base.yaml").write_text(format_config_yaml(config))
    path = tmp_path / "child.yaml"
    path.write_text("extends: base.yaml\nmodel: {inputs: [y, z, x]}\n")
    built = build_experiment(load_config(path))
    batch = next(iter(built.data.val_dataloader()))
    features = built.training_module.model(batch.inputs).features["embedding"]
    torch.testing.assert_close(features[:3, 0], torch.tensor([17.0, 18.0, 16.0]))


@pytest.mark.parametrize(
    ("margin", "pattern"),
    [
        (0, r"tasks\.score\.loss.*TripletMarginLoss.*margin"),
        ("invalid", r"tasks\.score\.loss.*triplet.*margin"),
    ],
)
def test_triplet_constructor_errors_include_the_loss_path(tmp_path: Path, margin: int | str, pattern: str) -> None:
    raw = _config(tmp_path, "triplet")
    raw["tasks"]["score"]["loss"]["margin"] = margin
    with pytest.raises(ConfigError, match=pattern) as error:
        build_experiment(ExperimentConfig.model_validate(raw))
    assert error.value.__cause__ is not None
