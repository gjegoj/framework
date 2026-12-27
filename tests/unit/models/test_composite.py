"""Model routing, named activations, and independent prediction heads."""

from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from typing import Any

import pytest
import torch
from torch import Tensor, nn

from mlfw.core import ConfigError, InputInfo, Layout, Modality, ModelError, TensorInfo
from mlfw.models.base import FeatureKey, ImageModel, Model
from mlfw.models.heads import ConvHead, Head, LinearHead, MLPHead


class _Fusion(Model):
    def __init__(self) -> None:
        super().__init__()
        self.merge = nn.Identity()
        self.calls = 0

    @property
    def feature_info(self) -> Mapping[str, TensorInfo]:
        return {"pooled": TensorInfo(channels=2, layout=Layout.GLOBAL)}

    def extract_features(self, inputs: Mapping[str, Any]) -> dict[str, Tensor]:
        self.calls += 1
        left, right = inputs["views"].unbind(dim=1)
        pooled = self.merge(left + right + inputs["offset"])
        return {"pooled": pooled.relu_()}


def _inputs() -> dict[str, Tensor]:
    return {"views": torch.tensor([[[-1.0, 3.0], [-4.0, 1.0]]]), "offset": torch.ones(1, 2)}


def test_named_features_shared_projection_and_local_features_keep_gradients() -> None:
    model = _Fusion()
    projection = nn.Linear(2, 3)
    model.configure_features({"merged": "merge"}, projection=projection)
    model.add_head(
        "score", "embedding", MLPHead(3, 1, hidden_features=4), features={"hidden": "fc1", "activated": "activation1"}
    )
    model.add_head("other", "merged", LinearHead(2, 1))

    result = model(_inputs())

    assert model.calls == 1
    torch.testing.assert_close(result.features["merged"], torch.tensor([[-4.0, 5.0]]))
    torch.testing.assert_close(result.features["embedding"], projection(torch.tensor([[0.0, 5.0]])))
    assert result.head_features["score"]["hidden"].shape == (1, 4)
    torch.testing.assert_close(
        result.head_features["score"]["activated"], result.head_features["score"]["hidden"].relu()
    )
    assert set(result.outputs) == {"score", "other"}
    sum(result.outputs.values(), result.head_features["score"]["hidden"].sum()).sum().backward()
    assert projection.weight.grad is not None


def test_width_error_mentions_source_and_expected_channels() -> None:
    model = _Fusion()
    model.add_head("score", "pooled", LinearHead(3, 1), in_features=3)
    with pytest.raises(ModelError, match=r"pooled.*3.*2"):
        model(_inputs())


def test_unknown_head_source_reports_plain_feature_names() -> None:
    with pytest.raises(ConfigError) as error:
        _Fusion().add_head("score", FeatureKey.DECODER, LinearHead(2, 1))
    assert str(error.value) == (
        "Head 'score' references unknown model feature 'decoder'. Available: ['embedding', 'pooled']."
    )


@pytest.mark.parametrize("name", ["type", "eval", "keys", "a.b", ""])
def test_invalid_head_names_raise_config_error(name: str) -> None:
    with pytest.raises(ConfigError):
        _Fusion().add_head(name, "pooled", LinearHead(2, 1))


@pytest.mark.parametrize("path", ["missing", "heads", "heads.score"])
def test_model_alias_must_resolve_inside_feature_extractor(path: str) -> None:
    with pytest.raises(ConfigError):
        _Fusion().configure_features({"selected": path})


def test_projection_publishes_pooled_embedding_and_aliases_without_spatial_features() -> None:
    class _WithSpatial(_Fusion):
        @property
        def feature_info(self) -> Mapping[str, TensorInfo]:
            return {
                "pooled": TensorInfo(channels=2, layout=Layout.GLOBAL),
                "decoder": TensorInfo(channels=2, layout=Layout.SPATIAL),
            }

        def extract_features(self, inputs: Mapping[str, Any]) -> dict[str, Tensor]:
            base = super().extract_features(inputs)
            return {**base, "decoder": torch.zeros(1, 2, 2, 2)}

    model = _WithSpatial()
    projection = MLPHead(2, 1, hidden_features=[4])
    model.configure_features({"projected": "projection.fc1"}, projection=projection)
    result = model(_inputs())
    assert set(result.features) == {"pooled", "embedding", "projected"}
    assert result.features["projected"].shape == (1, 4)
    torch.testing.assert_close(result.features["pooled"], torch.tensor([[0.0, 5.0]]))
    torch.testing.assert_close(result.features["embedding"], projection(torch.tensor([[0.0, 5.0]])))


def test_available_features_unifies_native_embedding_projection_and_aliases() -> None:
    model = _Fusion()
    assert model.available_features == {
        "pooled": TensorInfo(channels=2, layout=Layout.GLOBAL),
        "embedding": TensorInfo(channels=2, layout=Layout.GLOBAL),
    }
    model.configure_features({"merged": "merge"}, projection=nn.Linear(2, 5))
    assert model.available_features == {
        "pooled": TensorInfo(channels=2, layout=Layout.GLOBAL),
        "embedding": TensorInfo(channels=5, layout=Layout.GLOBAL),
        "merged": None,
    }


def test_unknown_exposed_feature_reports_the_available_names() -> None:
    with pytest.raises(ConfigError, match=r"missing.*embedding.*pooled"):
        _Fusion().expose_features(("missing",))


def test_model_rejects_declaring_both_pooled_and_embedding() -> None:
    class Ambiguous(_Fusion):
        feature_info: Mapping[str, TensorInfo] = {key: TensorInfo(Layout.GLOBAL, 2) for key in ("pooled", "embedding")}

    with pytest.raises(ConfigError, match=r"pooled.*embedding"):
        Ambiguous().add_head("score", "embedding", LinearHead(2, 1))


def test_model_cannot_overwrite_an_undeclared_embedding() -> None:
    class Ambiguous(_Fusion):
        def extract_features(self, inputs: Mapping[str, Any]) -> dict[str, Tensor]:
            return {**super().extract_features(inputs), "embedding": inputs["offset"]}

    with pytest.raises(ModelError, match=r"pooled.*embedding"):
        Ambiguous().forward_features(_inputs())


@pytest.mark.parametrize("names", [("embedding",), ("pooled", "descriptor")])
def test_native_feature_reaches_the_head_and_keeps_gradients(names: tuple[str, ...]) -> None:
    class Custom(Model):
        feature_info: Mapping[str, TensorInfo] = {name: TensorInfo(Layout.GLOBAL, 1) for name in names}

        def extract_features(self, inputs: Mapping[str, Any]) -> dict[str, Tensor]:
            return {key: inputs[key] for key in self.feature_info}

    model = Custom()
    source = names[-1]
    head = LinearHead(1, 1, bias=False)
    nn.init.ones_(head.fc.weight)
    model.add_head("score", source, head)
    weight = torch.tensor(3.0, requires_grad=True)
    values = torch.tensor([[1.0], [2.0]])
    scores = model({"pooled": values, source: weight * values}).outputs["score"]
    torch.testing.assert_close(scores, torch.tensor([[3.0], [6.0]]))
    scores.sum().backward()
    torch.testing.assert_close(weight.grad, torch.tensor(3.0))


@pytest.mark.parametrize("projection", [nn.Flatten(start_dim=0), nn.MaxPool1d(2, return_indices=True)])
def test_projection_must_return_a_matrix(projection: nn.Module) -> None:
    model = _Fusion()
    model.configure_features({}, projection)
    with pytest.raises(ModelError, match="projection"):
        model.forward_features(_inputs())


def test_projection_cannot_drop_rows() -> None:
    class FirstRow(nn.Module):
        def forward(self, pooled: Tensor) -> Tensor:
            return pooled[:1]

    model = _Fusion()
    model.configure_features({}, FirstRow())
    with pytest.raises(ModelError, match=r"projection.*2.*\(1, 2\)"):
        model({name: value.expand(2, *value.shape[1:]) for name, value in _inputs().items()})


def test_projection_rejects_pooling_at_configuration_time() -> None:
    model = _Fusion()
    with pytest.raises(ConfigError, match="pooling"):
        model.configure_features({}, projection=MLPHead(2, 3, hidden_features=[4], pooling="avg"))


def test_repeated_hook_execution_is_ambiguous() -> None:
    class _Repeated(_Fusion):
        def extract_features(self, inputs: Mapping[str, Any]) -> dict[str, Tensor]:
            self.merge(inputs["offset"])
            return super().extract_features(inputs)

    model = _Repeated()
    model.configure_features({"merged": "merge"})
    with pytest.raises(ModelError, match=r"merged.*more than once"):
        model(_inputs())


def test_cross_entropy_and_mse_share_one_embedding_and_accumulate_gradients() -> None:
    model = _Fusion()
    projection = LinearHead(2, 3)
    model.configure_features({}, projection)
    model.add_head("label", "embedding", LinearHead(3, 2))
    model.add_head("score", "embedding", LinearHead(3, 1))

    result = model(_inputs())
    classification = nn.functional.cross_entropy(result.outputs["label"], torch.tensor([1]))
    regression = nn.functional.mse_loss(result.outputs["score"], torch.tensor([[2.0]]))
    weight = projection.fc.weight
    first = torch.autograd.grad(classification, weight, retain_graph=True)[0]
    second = torch.autograd.grad(regression, weight, retain_graph=True)[0]
    (classification + regression).backward()

    assert model.calls == 1
    assert weight.grad is not None
    torch.testing.assert_close(weight.grad, first + second)


def test_custom_head_owns_width_semantics_for_token_sequence() -> None:
    class _Tokens(_Fusion):
        def extract_features(self, inputs: Mapping[str, Any]) -> dict[str, Tensor]:
            self.merge(inputs["tokens"])
            return {"pooled": inputs["tokens"].mean(dim=1)}

    class _LastToken(Head):
        def forward(self, inputs: Tensor) -> Tensor:
            return inputs[:, -1]

    model = _Tokens()
    model.configure_features({"tokens": "merge"})
    model.add_head("last", "tokens", _LastToken(), in_features=2)
    tokens = torch.arange(6).reshape(1, 3, 2).float()
    result = model({"tokens": tokens})
    torch.testing.assert_close(result.outputs["last"], torch.tensor([[4.0, 5.0]]))


@pytest.mark.parametrize("head_type", [LinearHead, MLPHead])
def test_average_pooling_belongs_to_the_individual_head(head_type: type[Head]) -> None:
    head = (
        MLPHead(2, 1, hidden_features=[2], pooling="avg") if head_type is MLPHead else LinearHead(2, 1, pooling="avg")
    )
    spatial = torch.arange(16).reshape(2, 2, 2, 2).float()
    output = head(spatial)
    pooled = spatial.mean(dim=(-1, -2))
    expected = (
        head.fc(pooled)
        if isinstance(head, LinearHead)
        else head.get_submodule("fc2")(head.get_submodule("fc1")(pooled).relu())
    )
    torch.testing.assert_close(output, expected)


@pytest.mark.parametrize("mode", ["max", "avgmax", "catavgmax"])
def test_adaptive_pooling_feeds_the_predictor(mode: str) -> None:
    head = LinearHead(2, 1, pooling=mode)
    features = torch.arange(24).reshape(2, 2, 2, 3).float()
    avg, maximum = features.mean((2, 3)), features.amax((2, 3))
    expected = {"max": maximum, "avgmax": (avg + maximum) / 2, "catavgmax": torch.cat((avg, maximum), dim=1)}
    torch.testing.assert_close(head(features), head.fc(expected[mode]))


@pytest.mark.parametrize("mode", ["attention", "rot_attention"])
@pytest.mark.parametrize("mlp", [False, True])
def test_attention_pooling_trains_on_rectangular_feature_maps(mode: str, mlp: bool) -> None:
    head = MLPHead(8, 3, hidden_features=4, pooling=mode) if mlp else LinearHead(8, 3, pooling=mode)
    for size in [(3, 5), (4, 4)]:
        features = torch.randn(2, 8, *size, requires_grad=True)
        logits = head(features)
        assert logits.shape == (2, 3)
        logits.sum().backward()
        assert features.grad is not None
    assert head.get_submodule("pooling.qkv").get_parameter("weight").grad is not None


def test_rotary_head_rejects_incompatible_channel_count_at_build() -> None:
    with pytest.raises(ConfigError, match="divisible by 4"):
        LinearHead(6, 3, pooling="rot_attention")


def test_mlp_regularization_is_disabled_by_default() -> None:
    head = MLPHead(2, 1, hidden_features=[3, 4])
    assert list(dict(head.named_children())) == ["fc1", "activation1", "fc2", "activation2", "fc3"]


def test_mlp_forward_ignores_extra_child_modules_and_preserves_fc_paths() -> None:
    head = MLPHead(2, 1, hidden_features=[4])
    x = torch.randn(2, 2)
    expected = head(x)
    head.unused = nn.Linear(1, 3)
    torch.testing.assert_close(head(x), expected)
    assert isinstance(head.get_submodule("fc1"), nn.Linear)
    assert isinstance(head.get_submodule("fc2"), nn.Linear)


def test_mlp_forward_uses_replaced_submodule_after_set_submodule() -> None:
    head = MLPHead(2, 1, hidden_features=[4])
    x = torch.randn(2, 2)
    replacement = nn.Linear(4, 3)
    head.set_submodule("fc2", replacement)
    expected = replacement(head.get_submodule("activation1")(head.get_submodule("fc1")(x)))
    torch.testing.assert_close(head(x), expected)


def test_projection_registry_injects_in_features() -> None:
    from mlfw.models import projection_registry

    assert projection_registry.injected_params == frozenset({"in_features"})
    assert projection_registry.get("conv") is ConvHead


def test_linear_and_mlp_heads_respect_bias_flag() -> None:
    linear = LinearHead(4, 2, bias=False)
    assert linear.fc.bias is None
    assert set(linear.state_dict()) == {"fc.weight"}

    mlp = MLPHead(4, 2, hidden_features=[3], bias=False)
    assert set(mlp.state_dict()) == {"fc1.weight", "fc2.weight"}


def test_pooled_head_rejects_token_layout() -> None:
    head = LinearHead(16, 2)
    with pytest.raises(ConfigError, match="token"):
        head.validate_layout(TensorInfo(Layout.TOKENS, 16), TensorInfo(Layout.GLOBAL, 2))


def test_configure_features_rejects_reconfiguration_after_adding_heads() -> None:
    model = _Fusion()
    model.configure_features({"merged": "merge"})
    model.add_head("score", "merged", LinearHead(2, 1))
    with pytest.raises(ConfigError, match="after heads have been added"):
        model.configure_features({})


@pytest.mark.parametrize("kernel_size", [1, 3])
def test_conv_head_preserves_resolution_and_supports_bias_flag(kernel_size: int) -> None:
    head = ConvHead(8, 3, kernel_size=kernel_size, bias=False)
    assert set(head.state_dict()) == {"conv.weight"}
    head.validate_layout(TensorInfo(Layout.SPATIAL, 8), TensorInfo(Layout.SPATIAL, 3))
    features = torch.randn(2, 8, 12, 16)
    assert head(features).shape == (2, 3, 12, 16)


@pytest.mark.parametrize("bad_kernel", [0, -1, 2, 4, True])
def test_conv_head_rejects_non_odd_positive_kernel_size(bad_kernel: Any) -> None:
    with pytest.raises(ConfigError, match="kernel_size"):
        ConvHead(8, 3, kernel_size=bad_kernel)


def test_conv_head_rejects_non_spatial_layout_and_rank() -> None:
    head = ConvHead(8, 3)
    with pytest.raises(ConfigError, match="spatial logits"):
        head.validate_layout(TensorInfo(Layout.SPATIAL, 8), TensorInfo(Layout.GLOBAL, 3))
    with pytest.raises(ConfigError, match="spatial feature map"):
        head.validate_layout(TensorInfo(Layout.GLOBAL, 8), TensorInfo(Layout.SPATIAL, 3))
    with pytest.raises(ModelError, match=r"\[B,C,H,W\]"):
        head(torch.randn(2, 8))


def test_mlp_normalizes_pooled_channels_and_drops_only_before_output() -> None:
    head = MLPHead(2, 1, hidden_features=3, pooling="catavgmax", norm="layernorm", dropout=1.0)
    features = torch.arange(16).reshape(2, 2, 2, 2).float()
    pooled = torch.cat((features.mean((2, 3)), features.amax((2, 3))), dim=1)
    normalized = torch.nn.functional.layer_norm(pooled, (4,))
    hidden = head.get_submodule("fc1")(normalized).relu()
    output_layer = head.get_submodule("fc2")
    torch.testing.assert_close(head(features), output_layer(torch.zeros_like(hidden)))
    torch.testing.assert_close(head.eval()(features), output_layer(hidden))


@pytest.mark.parametrize("norm", ["rmsnorm", "batch_norm_1d", "groupnorm1"])
def test_mlp_supports_timm_vector_norms(norm: str) -> None:
    head = MLPHead(8, 2, hidden_features=4, norm=norm)
    features = torch.randn(4, 8, requires_grad=True)
    head(features).sum().backward()
    assert features.grad is not None
    assert head.get_parameter("norm.weight").grad is not None


@pytest.mark.parametrize("norm", ["batchnorm", "layer_norm_2d", "groupnorm"])
def test_mlp_rejects_norm_incompatible_with_pooled_shape(norm: str) -> None:
    with pytest.raises(ConfigError, match="norm"):
        MLPHead(8, 2, hidden_features=4, norm=norm)


@pytest.mark.parametrize("options", [{"norm": "unknown"}, {"dropout": -0.1}, {"dropout": 1.1}, {"dropout": True}])
def test_mlp_rejects_invalid_regularization(options: dict[str, Any]) -> None:
    with pytest.raises(ConfigError, match=next(iter(options))):
        MLPHead(2, 1, hidden_features=3, **options)


def test_prelu_hidden_layers_have_independent_trainable_weights() -> None:
    head = MLPHead(2, 1, hidden_features=[3, 4], activation="prelu")
    first = head.get_parameter("activation1.weight")
    second = head.get_parameter("activation2.weight")
    assert first is not second
    head(torch.randn(5, 2)).sum().backward()
    assert first.grad is not None and second.grad is not None


@pytest.mark.parametrize("activation", ["", "unknown"])
def test_mlp_rejects_invalid_activation(activation: str) -> None:
    with pytest.raises(ConfigError, match="activation"):
        MLPHead(2, 1, hidden_features=4, activation=activation)


def test_conditional_hook_cannot_return_previous_activation() -> None:
    class _Conditional(_Fusion):
        def extract_features(self, inputs: Mapping[str, Any]) -> dict[str, Tensor]:
            if "offset" in inputs:
                self.merge(inputs["offset"])
            return {"pooled": inputs["views"][:, 0]}

    model = _Conditional()
    model.configure_features({"merged": "merge"})
    model(_inputs())
    with pytest.raises(ModelError, match=r"did not execute.*merged"):
        model({"views": _inputs()["views"]})


def test_overlapping_forwards_capture_only_their_own_activations() -> None:
    barrier = Barrier(2, timeout=5)

    class _Concurrent(_Fusion):
        def extract_features(self, inputs: Mapping[str, Any]) -> dict[str, Tensor]:
            pooled = self.merge(inputs["offset"])
            barrier.wait()
            return {"pooled": pooled}

    model = _Concurrent()
    model.configure_features({"merged": "merge"})
    batches = [{"offset": torch.full((1, 2), i)} for i in range(2)]
    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(model, batches))

    for batch, result in zip(batches, results, strict=True):
        torch.testing.assert_close(result.features["merged"], batch["offset"])


class _CountingImageModel(ImageModel):
    feature_info: Mapping[str, TensorInfo] = {
        "unpooled": TensorInfo(Layout.SPATIAL, 1),
        "pooled": TensorInfo(Layout.GLOBAL, 1),
    }

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Conv2d(1, 1, kernel_size=1, bias=False)
        nn.init.ones_(self.encoder.weight)
        self.encoder_calls = 0
        head = LinearHead(1, 1)
        nn.init.ones_(head.fc.weight)
        nn.init.zeros_(head.fc.bias)
        self.add_head("task", "embedding", head)

    def encode_images(self, images: Tensor) -> dict[str, Tensor]:
        self.encoder_calls += 1
        encoded = self.encoder(images)
        return {"unpooled": encoded, "pooled": encoded.mean(dim=(2, 3))}


def _images(*names: str) -> dict[str, InputInfo]:
    return {name: InputInfo(name, Modality.IMAGE) for name in names}


def test_exposed_features_preserve_gradients_and_default_stays_minimal() -> None:
    model = _CountingImageModel()
    inputs = {"image": torch.ones(3, 1, 4, 4)}
    assert set(model(inputs).features) == {"embedding"}
    model.encoder_calls = 0
    model.expose_features(("pooled", "unpooled"))
    result = model(inputs)
    assert model.encoder_calls == 1
    assert result.features["pooled"] is result.features["embedding"]
    assert result.features["unpooled"].shape == (3, 1, 4, 4)
    torch.testing.assert_close(result.outputs["task"], torch.ones(3, 1))
    result.features["unpooled"].mean().backward()
    torch.testing.assert_close(model.encoder.weight.grad, torch.ones_like(model.encoder.weight))


def test_image_model_requires_an_image_stream() -> None:
    with pytest.raises(ConfigError, match="at least one image"):
        _CountingImageModel().resolve_inputs({"text": InputInfo("text", Modality.TEXT)})


@pytest.mark.parametrize("image", [torch.zeros(2, 1, 4, 4, dtype=torch.uint8), torch.zeros(1, 4, 4)])
def test_single_image_requires_a_floating_point_batch(image: Tensor) -> None:
    model = _CountingImageModel()
    model.resolve_inputs(_images("photo"))
    with pytest.raises(ModelError, match=r"floating-point \[B, C, H, W\].*photo") as error:
        model.extract_features({"photo": image})
    assert str(tuple(image.shape)) in str(error.value)
    assert str(image.dtype) in str(error.value)
    assert model.encoder_calls == 0


@pytest.mark.parametrize("single", ["right", ["right"]])
def test_image_model_resolves_each_layout_in_one_call(single: str | list[str]) -> None:
    model = _CountingImageModel()
    pair = _images("left", "right")
    left = torch.tensor([[[[1.0]]], [[[3.0]]]])
    right = left + 1

    model.resolve_inputs(pair, inputs=["right", "left"])
    result = model({"left": left, "right": right})
    torch.testing.assert_close(result.outputs["task"], torch.tensor([[[2.0], [1.0]], [[4.0], [3.0]]]))

    model.resolve_inputs(_images("photo"), views=2)
    result = model({"photo": torch.stack((left, right), dim=1)})
    torch.testing.assert_close(result.outputs["task"], torch.tensor([[[1.0], [2.0]], [[3.0], [4.0]]]))

    model.resolve_inputs(pair, inputs=single)
    result = model({"right": right})
    torch.testing.assert_close(result.outputs["task"], torch.tensor([[2.0], [4.0]]))
    assert model.encoder_calls == 3


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({}, r"model\.inputs.*a.*b"),
        ({"inputs": ("a", "b"), "views": 2}, "views"),
        ({"inputs": ("b", "missing")}, "missing"),
        ({"inputs": ("a", "text")}, "text"),
        ({"inputs": "text"}, "text"),
        ({"inputs": ("a", "b", "b")}, "duplicate"),
        ({"inputs": {"a", "b"}}, "sequence"),
        ({"inputs": {"a": 1, "b": 2}}, "sequence"),
        ({"inputs": 42}, "sequence"),
        ({"inputs": []}, "empty"),
        ({"inputs": " "}, "empty"),
        ({"inputs": "a", "views": True}, "views"),
        ({"inputs": "b", "views": 0}, "views"),
    ],
)
def test_failed_image_selection_preserves_the_previous_views(options: dict[str, Any], match: str) -> None:
    model = _CountingImageModel()
    model.resolve_inputs(_images("photo"), views=2)
    inputs = _images("a", "b")
    inputs["text"] = InputInfo("text", Modality.TEXT)
    with pytest.raises(ConfigError, match=match):
        model.resolve_inputs(inputs, **options)

    result = model({"photo": torch.tensor([1.0, 2.0]).reshape(1, 2, 1, 1, 1)})
    torch.testing.assert_close(result.outputs["task"], torch.tensor([[[1.0], [2.0]]]))


def test_image_model_named_inputs_preserve_row_order_gradients_and_state_dict() -> None:
    model = _CountingImageModel()
    state_keys_before = set(model.state_dict())
    names = ("anchor", "positive", "negative")
    model.resolve_inputs(_images(*names), inputs=names)
    assert set(model.state_dict()) == state_keys_before

    anchor = torch.tensor([[[[1.0]]], [[[4.0]]]], requires_grad=True)
    positive = torch.tensor([[[[2.0]]], [[[5.0]]]], requires_grad=True)
    negative = torch.tensor([[[[3.0]]], [[[6.0]]]], requires_grad=True)
    result = model({"negative": negative, "anchor": anchor, "positive": positive})

    assert model.encoder_calls == 1
    expected = torch.tensor([[1.0], [2.0], [3.0], [4.0], [5.0], [6.0]])
    assert state_keys_before
    torch.testing.assert_close(result.features["embedding"], expected, rtol=0.0, atol=0.0)
    torch.testing.assert_close(result.outputs["task"], expected.view(2, 3, 1), rtol=0.0, atol=0.0)
    result.outputs["task"].sum().backward()
    for tensor in (anchor, positive, negative):
        assert tensor.grad is not None and torch.all(tensor.grad == 1.0)


def test_image_model_stacked_views_preserve_row_order_and_gradients() -> None:
    model = _CountingImageModel()
    state_keys_before = set(model.state_dict())
    model.resolve_inputs(_images("photo"), inputs="photo", views=2)
    assert set(model.state_dict()) == state_keys_before

    stacked = torch.tensor([[[[[1.0]]], [[[2.0]]]], [[[[3.0]]], [[[4.0]]]]], requires_grad=True)
    result = model({"photo": stacked})

    assert model.encoder_calls == 1
    expected = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
    assert state_keys_before
    torch.testing.assert_close(result.features["embedding"], expected, rtol=0.0, atol=0.0)
    torch.testing.assert_close(result.outputs["task"], expected.view(2, 2, 1), rtol=0.0, atol=0.0)
    result.outputs["task"].sum().backward()
    assert stacked.grad is not None and torch.all(stacked.grad == 1.0)


def test_grouped_model_cannot_silently_drop_an_image() -> None:
    model = _CountingImageModel()
    with pytest.raises(ConfigError, match=r"model\.inputs.*negative"):
        model.resolve_inputs(_images("anchor", "positive", "negative"), inputs=["anchor", "positive"])


@pytest.mark.parametrize(
    ("positive", "match"),
    [
        (torch.zeros(2, 1, 6, 6), "positive.*does not match.*anchor"),
        (torch.zeros(2, 1, 4, 4, dtype=torch.float64), "positive.*does not match.*anchor"),
        (torch.zeros(2, 1, 4, 4, device="meta"), "positive.*does not match.*anchor"),
        (torch.zeros(2, 1, 4, 4, dtype=torch.uint8), "floating-point.*positive"),
        (torch.zeros(2, 4, 4), "floating-point.*positive"),
    ],
)
def test_named_images_identify_the_incompatible_input(positive: Tensor, match: str) -> None:
    model = _CountingImageModel()
    names = ("anchor", "positive", "negative")
    model.resolve_inputs(_images(*names), inputs=names)
    image = torch.zeros(2, 1, 4, 4)
    with pytest.raises(ModelError, match=match):
        model({"anchor": image, "positive": positive, "negative": image})


def test_named_images_require_floating_point_even_when_dtypes_match() -> None:
    model = _CountingImageModel()
    names = ("anchor", "positive", "negative")
    model.resolve_inputs(_images(*names), inputs=names)
    image = torch.zeros(2, 1, 4, 4, dtype=torch.uint8)
    with pytest.raises(ModelError, match=r"floating-point.*anchor"):
        model({"anchor": image, "positive": image, "negative": image})


def test_stacked_views_require_the_configured_count() -> None:
    views_model = _CountingImageModel()
    views_model.resolve_inputs(_images("photo"), inputs=["photo"], views=2)
    with pytest.raises(ModelError, match=r"\[B, 2, C, H, W\]"):
        views_model({"photo": torch.zeros(2, 3, 1, 4, 4)})


def test_resolving_single_image_after_grouping_restores_ordinary_predictions() -> None:
    model = _CountingImageModel()
    model.resolve_inputs(_images("a", "b"), inputs=("a", "b"))
    model.resolve_inputs(_images("photo"))
    torch.testing.assert_close(model({"photo": torch.ones(2, 1, 1, 1)}).outputs["task"], torch.ones(2, 1))


@pytest.mark.parametrize("bad_output", [torch.zeros(2, 1), torch.zeros(4), torch.zeros(4, 1, dtype=torch.long)])
def test_grouped_model_rejects_malformed_flat_head_output(bad_output: Tensor) -> None:
    class BrokenHead(nn.Module):
        def forward(self, inputs: Tensor) -> Tensor:
            return bad_output

    model = _CountingImageModel()
    model.resolve_inputs(_images("image"), views=2)
    model.heads["task"] = BrokenHead()
    with pytest.raises(ModelError, match="task"):
        model({"image": torch.ones(2, 2, 1, 1, 1)})


def test_named_fp16_inputs_keep_dtype_when_stacked_under_bfloat16_autocast() -> None:
    model = _CountingImageModel()
    model.resolve_inputs(_images("a", "b"), inputs=("a", "b"))
    inputs = {"a": torch.ones(2, 1, 1, 1, dtype=torch.float16), "b": torch.zeros(2, 1, 1, 1, dtype=torch.float16)}
    with torch.autocast("cpu", dtype=torch.bfloat16):
        predictions = model(inputs).outputs["task"]
    torch.testing.assert_close(predictions, torch.tensor([[[1.0], [0.0]], [[1.0], [0.0]]], dtype=torch.bfloat16))


def test_image_model_forward_images_preserves_grouping_and_runs_projection_and_hooks() -> None:
    class _HookedImageModel(ImageModel):
        feature_info: Mapping[str, TensorInfo] = {"pooled": TensorInfo(Layout.GLOBAL, 2)}

        def __init__(self) -> None:
            super().__init__()
            self.scale = nn.Linear(2, 2)

        def encode_images(self, images: Tensor) -> dict[str, Tensor]:
            return {"pooled": self.scale(images.mean(dim=(-2, -1)))}

    model = _HookedImageModel().eval()
    projection = nn.Linear(2, 3)
    model.configure_features({"scaled": "scale"}, projection=projection)
    model.add_head("emb", "embedding", LinearHead(3, 4))
    model.add_head("aux", "scaled", LinearHead(2, 1))
    model.resolve_inputs(_images("anchor", "positive"), inputs=("anchor", "positive"))

    images = torch.randn(2, 2, 4, 4)
    selected = model.forward_images(images, heads=["emb"])
    assert list(selected) == ["emb"]
    assert selected["emb"].shape == (2, 4)
    assert model.inputs == ("anchor", "positive")
    assert model.views == 1

    single = _HookedImageModel().eval()
    single.load_state_dict(model.state_dict(), strict=False)
    single.configure_features({"scaled": "scale"}, projection=projection)
    single.add_head("emb", "embedding", LinearHead(3, 4))
    single.add_head("aux", "scaled", LinearHead(2, 1))
    single.heads.load_state_dict(model.heads.state_dict())
    expected = single({"image": images}).outputs
    actual = model.forward_images(images)
    for key in ("emb", "aux"):
        torch.testing.assert_close(actual[key], expected[key])

    with pytest.raises(ModelError, match=r"\[B, C, H, W\]"):
        model.forward_images(torch.randn(2, 2, 2, 4, 4))
