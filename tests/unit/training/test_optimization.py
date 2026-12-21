"""Unit tests for parameter grouping, WarmupCosineLR, and lazy training duration."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
from torch import Tensor, nn
from torch.optim import SGD
from torchmetrics import Metric

from mlfw.core import Batch, ConfigError, Layout, ModelOutput, Stage, TargetInfo, TensorInfo
from mlfw.losses import ArcFaceLoss, InfoNCELoss, NTXentLoss
from mlfw.models import CosineHead, Head, LinearHead
from mlfw.tasks import ClassificationTask, ContrastiveTask, MetricLearningTask, Task, TaskResult
from mlfw.training import TrainingModule, WarmupCosineLR
from mlfw.training.optimization import SHARED_GROUP, build_parameter_groups, training_duration


class _PassthroughHead(Head):
    """Parameterless head for testing 0-parameter task guards."""

    def forward(self, features: Tensor) -> Tensor:
        return features


class _MultiHeadModel(nn.Module):
    def __init__(self, heads: dict[str, nn.Module], *, with_shared: bool = True) -> None:
        super().__init__()
        self.encoder = nn.Linear(4, 4) if with_shared else nn.Identity()
        self.heads = nn.ModuleDict(heads)

    def forward(self, inputs: dict[str, Tensor]) -> ModelOutput:
        feat = self.encoder(inputs["x"])
        return ModelOutput(outputs={name: head(feat) for name, head in self.heads.items()})


class _ParameterizedMetric(Metric):
    full_state_update = False

    def __init__(self) -> None:
        super().__init__()
        self.extra_weight = nn.Parameter(torch.ones(2))

    def update(self, preds: Tensor, target: Tensor) -> None:
        return None

    def compute(self) -> Tensor:
        return self.extra_weight.sum()


class _ConstantTask(Task):
    def __init__(self, name: str, *, extra_param: nn.Parameter | None = None) -> None:
        super().__init__(TargetInfo(name), weight=1.0)
        self.set_loss(nn.Identity())
        if extra_param is not None:
            self.extra_param = extra_param

    @property
    def output_info(self) -> TensorInfo:
        return TensorInfo(layout=Layout.GLOBAL, channels=2)

    def compute_loss(self, model_output: ModelOutput, batch: Batch, stage: Stage) -> TaskResult:
        return TaskResult(loss=model_output.outputs[self.name].sum())

    def predict(self, output: Tensor) -> Tensor:
        return output


def test_parameter_groups_single_unnamed_group_when_no_task_lrs() -> None:
    model = _MultiHeadModel({"cls": LinearHead(4, 3), "id": CosineHead(4, 2)})
    cls_task = ClassificationTask(TargetInfo("cls", classes=("a", "b", "c")))
    cls_task.set_loss()
    id_task = MetricLearningTask(TargetInfo("id", classes=("a", "b")), embedding_dim=2)
    id_task.set_loss(ArcFaceLoss(num_classes=2, embedding_dim=2))

    groups = build_parameter_groups(model, {"cls": cls_task, "id": id_task})

    assert len(groups) == 1
    assert "name" not in groups[0]
    assert "lr" not in groups[0]
    expected = {id(p) for p in (*model.parameters(), *cls_task.parameters(), *id_task.parameters())}
    assert {id(p) for p in groups[0]["params"]} == expected


def test_parameter_groups_split_shared_heads_and_loss_parameters_and_keep_frozen() -> None:
    model = _MultiHeadModel(
        {
            "cls": LinearHead(4, 3),
            "cos": CosineHead(4, 2),
            "arc": LinearHead(4, 4),
            "ssl": _PassthroughHead(),
        }
    )
    for param in model.encoder.parameters():
        param.requires_grad_(False)

    cls_task = ClassificationTask(TargetInfo("cls", classes=("a", "b", "c")))
    cls_task.set_loss()
    cos_task = MetricLearningTask(TargetInfo("cos", classes=("a", "b")), embedding_dim=4)
    cos_task.set_loss(nn.CrossEntropyLoss())
    arc_task = MetricLearningTask(TargetInfo("arc", classes=("a", "b")), embedding_dim=4)
    arc_loss = ArcFaceLoss(num_classes=2, embedding_dim=4)
    arc_task.set_loss(arc_loss)
    ssl_task = ContrastiveTask(TargetInfo("ssl", has_target=False), embedding_dim=4)
    info_nce = InfoNCELoss(temperature=0.07, learnable_temperature=True)
    ssl_task.set_loss(info_nce)

    arc_task.lr = 1e-2
    ssl_task.lr = 5e-3
    tasks: dict[str, Task] = {"cls": cls_task, "cos": cos_task, "arc": arc_task, "ssl": ssl_task}
    groups = build_parameter_groups(model, tasks)

    assert [group["name"] for group in groups] == [SHARED_GROUP, "cls", "cos", "arc", "ssl"]
    by_name = {group["name"]: group for group in groups}

    assert {id(p) for p in by_name[SHARED_GROUP]["params"]} == {id(p) for p in model.encoder.parameters()}
    assert all(not p.requires_grad for p in by_name[SHARED_GROUP]["params"])
    assert "lr" not in by_name[SHARED_GROUP]
    assert "lr" not in by_name["cls"]
    assert "lr" not in by_name["cos"]
    assert by_name["arc"]["lr"] == pytest.approx(1e-2)
    assert by_name["ssl"]["lr"] == pytest.approx(5e-3)

    assert id(model.heads["cos"].prototypes) in {id(p) for p in by_name["cos"]["params"]}
    assert id(arc_loss.prototypes) in {id(p) for p in by_name["arc"]["params"]}
    assert {id(p) for p in model.heads["arc"].parameters()} <= {id(p) for p in by_name["arc"]["params"]}
    assert {id(p) for p in by_name["ssl"]["params"]} == {id(info_nce.log_scale)}


def test_parameter_groups_exclude_metric_modules_and_omit_empty_shared() -> None:
    model = _MultiHeadModel({"cls": LinearHead(4, 2)}, with_shared=False)
    task = ClassificationTask(TargetInfo("cls", classes=("a", "b")))
    task.set_loss()
    task.lr = 0.5
    metric = _ParameterizedMetric()

    module = TrainingModule(
        model=model,
        tasks={"cls": task},
        metrics={"cls": {None: {"custom": metric}}},
        optimizer_factory=lambda params: SGD(params, lr=0.1),
    )
    optimizer = module.configure_optimizers()
    assert isinstance(optimizer, SGD)
    assert len(optimizer.param_groups) == 1
    assert optimizer.param_groups[0]["name"] == "cls"
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.5)
    optimized_ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
    expected_ids = {id(p) for p in model.parameters()} | {id(p) for p in task.parameters()}
    live_metric_ids = {id(p) for p in module._metric_modules.parameters()}
    assert len(live_metric_ids) == 3  # cloned independently for train, val, and test
    assert optimized_ids == expected_ids
    assert optimized_ids.isdisjoint(live_metric_ids)


def test_parameter_groups_error_guards() -> None:
    model = _MultiHeadModel({"a": LinearHead(4, 2), "b": _PassthroughHead()})
    task_a = _ConstantTask("a")
    ssl_b = ContrastiveTask(TargetInfo("b", has_target=False), embedding_dim=4)
    ssl_b.set_loss(NTXentLoss(temperature=0.1))

    # 0-param task with lr (parameterless Head + fixed-temperature NTXentLoss)
    ssl_b.lr = 0.01
    with pytest.raises(ConfigError, match=r"tasks\.b\.lr.*owns no parameters"):
        build_parameter_groups(model, {"a": task_a, "b": ssl_b})
    ssl_b.lr = None

    # Task named "shared" colliding with shared remainder
    shared_model = _MultiHeadModel({"shared": LinearHead(4, 2)}, with_shared=True)
    shared_task = _ConstantTask("shared")
    shared_task.lr = 0.01
    with pytest.raises(ConfigError, match="collides with the shared parameter group name"):
        build_parameter_groups(shared_model, {"shared": shared_task})

    # Overlapping parameter across two tasks
    shared_param = nn.Parameter(torch.ones(2))
    overlap_model = _MultiHeadModel({"a": LinearHead(4, 2), "b": LinearHead(4, 2)})
    overlap_a = _ConstantTask("a", extra_param=shared_param)
    overlap_a.lr = 0.01
    with pytest.raises(ConfigError, match="claimed by both tasks 'a' and 'b'"):
        build_parameter_groups(
            overlap_model,
            {"a": overlap_a, "b": _ConstantTask("b", extra_param=shared_param)},
        )

    # 0-param model + 0-param task
    empty_model = _MultiHeadModel({"b": _PassthroughHead()}, with_shared=False)
    with pytest.raises(ConfigError, match="no parameters to optimize"):
        build_parameter_groups(empty_model, {"b": ssl_b})


def test_warmup_cosine_lr_exact_schedule_clamping_and_proportional_groups() -> None:
    p1 = nn.Parameter(torch.zeros(1))
    p2 = nn.Parameter(torch.zeros(1))
    optimizer = SGD([{"params": [p1], "lr": 0.1}, {"params": [p2], "lr": 1.0}])
    scheduler = WarmupCosineLR(optimizer, T_max=10, warmup_iters=2, start_lr_ratio=0.01, min_lr_ratio=0.01)

    def current() -> list[float]:
        return [float(group["lr"]) for group in optimizer.param_groups]

    # Step 0 (start of warmup): 0.01
    assert current() == pytest.approx([0.001, 0.01])

    # Step 1 (midpoint of warmup): 0.01 + 0.99 * 0.5 = 0.505
    optimizer.step()
    scheduler.step()
    assert current() == pytest.approx([0.0505, 0.505])

    # Step 2 (end of warmup / start of cosine): 1.0
    optimizer.step()
    scheduler.step()
    assert current() == pytest.approx([0.1, 1.0])

    # Advance through step 9 (final update) and step 10 (endpoint) and step 12 (clamped)
    for _ in range(7):
        optimizer.step()
        scheduler.step()
    expected_step9 = 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * 7 / 8))
    assert current() == pytest.approx([0.1 * expected_step9, expected_step9])

    optimizer.step()
    scheduler.step()  # step 10: exact endpoint
    assert current() == pytest.approx([0.001, 0.01])

    optimizer.step()
    scheduler.step()  # step 11: clamped
    optimizer.step()
    scheduler.step()  # step 12: clamped
    assert current() == pytest.approx([0.001, 0.01])


def test_warmup_cosine_lr_handles_t_max_one_and_checkpoint_resume_parity() -> None:
    p = nn.Parameter(torch.zeros(1))
    opt = SGD([p], lr=1.0)
    short = WarmupCosineLR(opt, T_max=1, warmup_ratio=0.1, min_lr_ratio=0.1)
    assert short.warmup_iters == 0
    assert opt.param_groups[0]["lr"] == pytest.approx(1.0)
    opt.step()
    short.step()
    assert opt.param_groups[0]["lr"] == pytest.approx(0.1)

    # Full run vs mid-run save/reload parity
    p_full = nn.Parameter(torch.zeros(1))
    opt_full = SGD([p_full], lr=0.2)
    sched_full = WarmupCosineLR(opt_full, T_max=8, warmup_ratio=0.25, start_lr_ratio=0.1, min_lr_ratio=0.05)

    p_resumed = nn.Parameter(torch.zeros(1))
    opt_resumed = SGD([p_resumed], lr=0.2)
    sched_resumed = WarmupCosineLR(opt_resumed, T_max=8, warmup_ratio=0.25, start_lr_ratio=0.1, min_lr_ratio=0.05)

    for _ in range(3):
        opt_full.step()
        sched_full.step()
        opt_resumed.step()
        sched_resumed.step()

    opt_state = opt_resumed.state_dict()
    sched_state = sched_resumed.state_dict()

    p_reloaded = nn.Parameter(torch.zeros(1))
    opt_reloaded = SGD([p_reloaded], lr=0.2)
    sched_reloaded = WarmupCosineLR(opt_reloaded, T_max=8, warmup_ratio=0.25, start_lr_ratio=0.1, min_lr_ratio=0.05)
    opt_reloaded.load_state_dict(opt_state)
    sched_reloaded.load_state_dict(sched_state)

    for _ in range(6):
        opt_full.step()
        sched_full.step()
        opt_reloaded.step()
        sched_reloaded.step()
        assert opt_reloaded.param_groups[0]["lr"] == pytest.approx(opt_full.param_groups[0]["lr"])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"T_max": 0, "warmup_iters": 0},
        {"T_max": True, "warmup_iters": 0},
        {"T_max": 5},
        {"T_max": 5, "warmup_iters": 1, "warmup_ratio": 0.2},
        {"T_max": 5, "warmup_iters": -1},
        {"T_max": 5, "warmup_iters": 5},
        {"T_max": 5, "warmup_iters": True},
        {"T_max": 5, "warmup_ratio": -0.1},
        {"T_max": 5, "warmup_ratio": 1.0},
        {"T_max": 5, "warmup_ratio": float("nan")},
        {"T_max": 5, "warmup_ratio": False},
        {"T_max": 5, "warmup_iters": 1, "start_lr_ratio": -0.01},
        {"T_max": 5, "warmup_iters": 1, "start_lr_ratio": 1.1},
        {"T_max": 5, "warmup_iters": 1, "start_lr_ratio": True},
        {"T_max": 5, "warmup_iters": 1, "min_lr_ratio": -0.01},
        {"T_max": 5, "warmup_iters": 1, "min_lr_ratio": float("inf")},
    ],
)
def test_warmup_cosine_lr_rejects_invalid_arguments(kwargs: dict[str, object]) -> None:
    opt = SGD([nn.Parameter(torch.zeros(1))], lr=0.1)
    with pytest.raises(ConfigError, match="WarmupCosineLR"):
        WarmupCosineLR(opt, **kwargs)  # type: ignore[arg-type]


def test_lazy_training_duration_behavior() -> None:
    # Unattached raises ConfigError only when queried
    with pytest.raises(ConfigError, match="not attached to a Trainer"):
        training_duration(None, "epoch")
    with pytest.raises(ConfigError, match="not attached to a Trainer"):
        training_duration(None, "step")

    # Epoch query never touches estimated_stepping_batches
    class _StubTrainer:
        max_epochs: int | None = 7

        @property
        def estimated_stepping_batches(self) -> int:
            raise AssertionError("estimated_stepping_batches should not be accessed for epoch duration")

    assert training_duration(_StubTrainer(), "epoch") == 7  # type: ignore[arg-type]

    # Invalid / infinite durations raise ConfigError
    assert training_duration(SimpleNamespace(max_epochs=4, estimated_stepping_batches=12), "step") == 12  # type: ignore[arg-type]
    with pytest.raises(ConfigError, match="max_epochs"):
        training_duration(SimpleNamespace(max_epochs=None), "epoch")  # type: ignore[arg-type]
    with pytest.raises(ConfigError, match="training steps"):
        training_duration(SimpleNamespace(estimated_stepping_batches=float("inf")), "step")  # type: ignore[arg-type]
    with pytest.raises(ConfigError, match="training steps"):
        training_duration(SimpleNamespace(estimated_stepping_batches=0), "step")  # type: ignore[arg-type]
