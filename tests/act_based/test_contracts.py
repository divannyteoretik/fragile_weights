from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from fragile_weights.act_based import input_tokens_type, la_dynamics
from fragile_weights.act_based.core import LALayerType, SingleLargeActivationInfo
from fragile_weights.act_based.la_selection_algorithms import (
    _recover_full_activation_idx,
    get_activations_over_threshold,
    get_topk_activations,
    get_topk_activations_first_large_layer,
)
from fragile_weights.act_based.layer_selection import LayerSelection
from fragile_weights.act_based.model_activation_data import (
    LayerIdx,
    ModelActivationData,
)
from fragile_weights.act_based.randomize_experiments import compute_random_dynamics
from fragile_weights.act_based.w_selection_algorithms import (
    get_massive_weights,
    get_topk_maxinput_weights,
    get_topk_maxinput_weights_global,
)
from fragile_weights.common.dataloader_params import LLMDataloaderParams
from fragile_weights.config.global_config import SaveActivationMode


def make_data(monkeypatch, *, with_bias=False):
    inputs = torch.tensor([[[1.0, 2.0]]])
    weights = torch.arange(1.0, 9.0).reshape(4, 2)
    bias = torch.ones(4) if with_bias else None
    activations = inputs @ weights.T
    if bias is not None:
        activations += bias
    hook = {
        "activations": {"proj": activations},
        "sublayers": {"proj": [LALayerType.MLP_UP, LALayerType.MLP_GATE]},
        "w_transposed": {"proj": True},
        "weights": {"proj": weights},
        "biases": {"proj": bias},
        "inputs": {"proj": inputs},
    }
    wrapper = SimpleNamespace(
        experts_info=None, model_type="gpt2", get_tokendim=lambda ndim: 1
    )
    return ModelActivationData(wrapper, [hook])


@pytest.mark.parametrize("with_bias", [False, True])
def test_fused_layer_offsets_and_optional_bias(monkeypatch, with_bias):
    data = make_data(monkeypatch, with_bias=with_bias)
    layer = data.get_layer(LayerIdx(0, LALayerType.MLP_GATE))
    assert layer.tensors["activations"].idx_offset == (0, 0, 2)
    assert ("biases" in layer.tensors) == with_bias
    activation = data.get_la_from_layer(layer, torch.tensor([[0, 0, 1]]))[0]
    assert activation.idx == (0, 0, 1)
    assert activation.offset == 2
    assert activation.get_full_weight_index(0) == (3, 0)
    assert isinstance(activation.value, float)
    assert (activation.bias is not None) == with_bias
    assert activation.get_weights_by_influence()
    assert data.compute_absmax_per_channel()[1]["offset"] == 2
    assert "proj" in str(data)
    data.log_activations_maxabs_info()


class AllLayers(LayerSelection):
    # Deliberately has no .layer_type attribute.
    def get_layers_idxs(self, data):
        return [layer.layer_idx for layer in data.traverse_all_layers()]


@pytest.mark.parametrize("selection", [None, AllLayers()])
def test_selection_uses_layer_data_and_public_selection_api(monkeypatch, selection):
    data = make_data(monkeypatch)
    activations = get_activations_over_threshold(data, False, 0, selection)
    assert len(activations) == 4
    first = get_topk_activations_first_large_layer(data, False, 1, selection)
    assert len(first) == 1
    assert first[0].idx == (0, 0, 1)


def test_topk_activations_reduces_batch_and_token_dims(monkeypatch):
    inputs = torch.tensor(
        [
            [[10.0, 1.0], [9.0, 2.0]],
            [[8.0, 20.0], [7.0, 3.0]],
        ]
    )
    weights = torch.eye(2)
    hook = {
        "activations": {"proj": inputs @ weights.T},
        "sublayers": {"proj": [LALayerType.MLP_DOWN]},
        "w_transposed": {"proj": True},
        "weights": {"proj": weights},
        "biases": {"proj": None},
        "inputs": {"proj": inputs},
    }
    wrapper = SimpleNamespace(
        experts_info=None, model_type="gpt2", get_tokendim=lambda ndim: 1
    )
    data = ModelActivationData(wrapper, [hook])

    # Transformer-block top-k is independent of LA selection and logging.
    block_topk = data.transformer_block_topk(2)
    assert [item.value for item in block_topk] == [20.0, 10.0]
    assert [item.index for item in block_topk] == [(1,), (0,)]
    assert all(item.layer_type == "MLP_DOWN" for item in block_topk)
    activations = get_topk_activations(data, False, 2)

    assert [activation.idx for activation in activations] == [
        (1, 0, 1),
        (0, 0, 0),
    ]
    assert torch.equal(activations[0].inputs, torch.tensor([8.0, 20.0]))
    selected = get_topk_maxinput_weights(activations, 1)
    assert selected[0].idx == (1, 1)


def test_full_index_recovery_supports_four_dimensional_layouts():
    gemma = torch.zeros(2, 3, 5, 4)
    gemma[1, 2, 3, 1] = -10
    assert _recover_full_activation_idx(gemma, (2, 1), (0, 2)) == (1, 2, 3, 1)

    qwen = torch.zeros(2, 5, 3, 4)
    qwen[1, 4, 2, 1] = -10
    assert _recover_full_activation_idx(qwen, (2, 1), (0, 1)) == (1, 4, 2, 1)


def test_deduplication_handles_missing_negative_token_dims_and_experts():
    data = ModelActivationData.__new__(ModelActivationData)
    activation = SingleLargeActivationInfo(
        layer_name="0.proj",
        layer_type=LALayerType.MLP_UP,
        block_idx=0,
        idx=(0, 0, 2),
        value=3.0,
        token_dim=-2,
    )
    other_token = replace(activation, idx=(0, 1, 2))
    other_expert = replace(activation, expert_block_idx=1)
    assert (
        len(data.filter_repeating_activations([activation, other_token, other_expert]))
        == 2
    )
    assert (
        len(
            data.filter_repeating_activations(
                [
                    replace(activation, token_dim=None),
                    replace(other_token, token_dim=None),
                ]
            )
        )
        == 2
    )


def test_missing_expert_block_has_clear_error(monkeypatch):
    data = make_data(monkeypatch)
    with pytest.raises(ValueError, match="has no expert layers"):
        data.get_layer(LayerIdx(0, LALayerType.MLP_UP, expert_block_idx=0))


@pytest.mark.parametrize(
    "select",
    [
        lambda la: la.get_weights_by_influence(),
        lambda la: get_massive_weights([la]),
        lambda la: get_topk_maxinput_weights([la], 1),
        lambda la: get_topk_maxinput_weights_global([la], 1),
    ],
)
def test_weight_selection_requires_captured_tensors(select):
    activation = SingleLargeActivationInfo(
        layer_name="0.proj",
        layer_type=LALayerType.MLP_UP,
        block_idx=0,
        idx=(0, 0, 0),
        value=1.0,
    )
    with pytest.raises(ValueError, match="captured"):
        select(activation)


def test_dataloader_batch_size_is_part_of_params(monkeypatch):
    params = LLMDataloaderParams(path="unused", n_samples=3, batch_size=1)
    calls = []

    def loader(dlp, tokenizer, device=None):
        calls.append((dlp, device))
        return [{"input_ids": torch.ones(3, 2), "attention_mask": torch.ones(3, 2)}]

    monkeypatch.setattr(input_tokens_type, "make_llm_padded_dataloader", loader)
    ids, mask = input_tokens_type._build_llm_inputs(None, params)
    assert ids.shape == mask.shape == (3, 2)
    assert calls[0][0].batch_size == 3
    assert calls[0][1] == "cpu"
    assert params.batch_size == 1

    model_inputs = input_tokens_type.get_calib_model_inputs(
        None,
        input_tokens_type.InputTokensType.CODEPARROT_DATASET,
        llm_dataloader_params=params,
    )
    assert model_inputs["input_ids"].shape == (3, 2)
    assert model_inputs["attention_mask"].shape == (3, 2)


def test_random_dynamics_requires_transform():
    with pytest.raises(ValueError, match="transform_weights_fn"):
        compute_random_dynamics(None, None, [{}])


def test_random_dynamics_samples_weight_and_bias_indices_without_mutating_source():
    layer = torch.nn.Linear(3, 2)
    wrapper = SimpleNamespace(get_layer_by_name=lambda name: layer)
    weights = [
        {
            "layer_name": "0.proj",
            "type": "weight",
            "idx": (0, 1),
            "activation_idx": (0, 0, 0),
            "activation_value": 1.0,
            "weight_value": torch.tensor(1.0),
        },
        {
            "layer_name": "0.proj",
            "type": "bias",
            "idx": 0,
            "activation_idx": (0, 0, 0),
            "activation_value": 1.0,
            "weight_value": torch.tensor(1.0),
        },
    ]
    infos = [
        {},
        {
            "iteration": 1,
            "input_tokens": [1],
            "weights_removed": weights,
            "activation_info": {"large_activations": [{"layer_name": "0.proj"}]},
        },
    ]
    captured = []
    results = compute_random_dynamics(
        wrapper,
        None,
        infos,
        transform_weights_fn=lambda model, edits: captured.extend(edits),
    )
    assert len(results) == 2
    assert len(captured) == 2
    assert 0 <= captured[0].idx[0] < 2
    assert 0 <= captured[0].idx[1] < 3
    assert 0 <= captured[1].idx < 2
    assert isinstance(captured[0].activation_idx, tuple)
    assert infos[1]["weights_removed"][0]["idx"] == (0, 1)


def _run_random_dynamics_indices(seed, *, eval_resets_numpy=False):
    layer = torch.nn.Linear(10, 10, bias=False)
    with torch.no_grad():
        layer.weight.fill_(1)
    wrapper = SimpleNamespace(
        get_layer_by_name=lambda name: layer,
        _model_original=layer,
    )
    source_weight = {
        "layer_name": "0.proj",
        "type": "weight",
        "idx": (0, 0),
        "activation_idx": (0, 0, 0),
        "activation_value": 1.0,
        "weight_value": torch.tensor(1.0),
    }
    infos = [
        {},
        {
            "iteration": 1,
            "input_tokens": [1],
            "weights_removed": [source_weight],
            "activation_info": {},
        },
        {
            "iteration": 2,
            "input_tokens": [1],
            "weights_removed": [source_weight],
            "activation_info": {},
        },
    ]
    captured = []

    def remove_weights(model_wrapper, edits):
        captured.extend(edits)
        for edit in edits:
            parameter = getattr(
                model_wrapper.get_layer_by_name(edit.layer_name), edit.type
            )
            with torch.no_grad():
                parameter[edit.idx] = 0

    def eval_fn(model):
        if eval_resets_numpy:
            import numpy as np

            np.random.seed(12345)
        return {}

    compute_random_dynamics(
        wrapper,
        None,
        infos,
        transform_weights_fn=remove_weights,
        eval_fn=eval_fn if eval_resets_numpy else None,
        seed=seed,
    )
    return [edit.idx for edit in captured]


def test_random_dynamics_seed_is_reproducible_and_changes_selection():
    assert _run_random_dynamics_indices(9) == _run_random_dynamics_indices(9)
    assert _run_random_dynamics_indices(0) != _run_random_dynamics_indices(1)


def test_random_dynamics_rng_is_not_reset_by_evaluation():
    seed0 = _run_random_dynamics_indices(0, eval_resets_numpy=True)
    seed1 = _run_random_dynamics_indices(1, eval_resets_numpy=True)
    assert seed0[1] != seed1[1]


def test_get_activations_info_sorts_float_values_by_magnitude(monkeypatch):
    activations = [
        SingleLargeActivationInfo(
            layer_name="0.proj",
            layer_type=LALayerType.MLP_UP,
            block_idx=0,
            idx=(0, 0, i),
            value=value,
        )
        for i, value in enumerate([2.0, -5.0, 0.0, 3.0])
    ]
    data = Mock()
    data.get_large_activations.return_value = activations
    data.get_all_activations_data.return_value = {}
    data.compute_absmax_per_channel.return_value = []
    data.transformer_block_topk.return_value = []
    monkeypatch.setattr(la_dynamics, "ModelActivationData", Mock(return_value=data))
    model = Mock(device="cpu")
    wrapper = SimpleNamespace(model=model, _model_original=model, blocks=[])

    result = la_dynamics.get_activations_info(
        wrapper,
        {"input_ids": torch.tensor([[1]])},
        lambda data: activations,
    )

    assert [la.value for la in result.large_activations] == [-5.0, 3.0, 2.0, 0.0]

    data.get_all_activations_data.reset_mock()
    data.compute_absmax_per_channel.reset_mock()
    result = la_dynamics.get_activations_info(
        wrapper,
        {"input_ids": torch.tensor([[1]])},
        lambda data: activations,
        save_activation_mode=SaveActivationMode.NONE,
    )
    assert result.activation_layers == {}
    assert result.absmax_per_channel is None
    data.get_all_activations_data.assert_not_called()
    data.compute_absmax_per_channel.assert_not_called()


def test_legacy_experiment_imports_resolve():
    import fragile_weights.act_based.experiment_03_breaking_models  # noqa: F401
