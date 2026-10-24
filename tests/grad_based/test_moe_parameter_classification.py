"""Offline contract tests for the MoE layouts in the installed Transformers.

These tests are intentionally coupled to the model implementations we support:
when Transformers changes an MoE layout, they should fail and prompt inspection
of `model.named_modules()` before new experiment results are produced.
"""

import re
from collections.abc import Callable

import pytest
import torch.nn as nn
from transformers import (
    AutoModelForCausalLM,
    Gemma4TextConfig,
    GptOssConfig,
    MixtralConfig,
    Qwen2MoeConfig,
)

from fragile_weights.grad_based.base.parameter_filters import (
    FILTERS,
    PhysicalRole,
    TransformerParameterAttributes,
    _is_experts_module,
    _is_router_module,
    get_parameter_infos,
)

EXPERT_PATH_RE = re.compile(r"(?:^|\.)experts(?:\.|$)")


class SyntheticRouter(nn.Module):
    pass


class SyntheticExperts(nn.Module):
    pass


def test_moe_class_name_detection():
    assert _is_router_module(SyntheticRouter())
    assert _is_experts_module(SyntheticExperts())
    assert not _is_router_module(nn.Linear(2, 2))
    assert not _is_experts_module(nn.Linear(2, 2))


def _gpt_oss():
    config = GptOssConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        num_local_experts=2,
        num_experts_per_tok=1,
        max_position_embeddings=64,
        sliding_window=8,
        layer_types=["full_attention"],
    )
    return AutoModelForCausalLM.from_config(config)


def _mixtral():
    config = MixtralConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        num_local_experts=2,
        num_experts_per_tok=1,
        max_position_embeddings=64,
        sliding_window=8,
    )
    return AutoModelForCausalLM.from_config(config)


def _qwen2_moe():
    config = Qwen2MoeConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        moe_intermediate_size=24,
        shared_expert_intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_experts=2,
        num_experts_per_tok=1,
        max_position_embeddings=64,
    )
    return AutoModelForCausalLM.from_config(config)


def _gemma4_moe():
    config = Gemma4TextConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        num_global_key_value_heads=1,
        global_head_dim=8,
        max_position_embeddings=64,
        sliding_window=8,
        layer_types=["full_attention"],
        enable_moe_block=True,
        num_experts=2,
        top_k_experts=1,
        moe_intermediate_size=24,
        hidden_size_per_layer_input=0,
        vocab_size_per_layer_input=64,
    )
    return AutoModelForCausalLM.from_config(config)


@pytest.mark.parametrize(
    "model_factory",
    [_gpt_oss, _mixtral, _qwen2_moe, _gemma4_moe],
    ids=["gpt-oss", "mixtral", "qwen2-moe", "gemma4-moe"],
)
def test_installed_moe_parameter_layout(
    model_factory: Callable[[], nn.Module],
):
    model = model_factory()
    infos = get_parameter_infos(model)
    block_parameters = set(FILTERS["transformer_block"].resolve(model))
    block_linear_parameters = set(
        FILTERS["transformer_block_linear_no_bias"].resolve(model)
    )
    mlp_down_parameters = set(FILTERS["mlp_down"].resolve(model))

    assert block_linear_parameters <= block_parameters
    assert mlp_down_parameters
    assert mlp_down_parameters <= block_linear_parameters
    assert all(
        not name.endswith((".bias", "_bias")) for name in block_linear_parameters
    )
    if model.config.model_type == "gemma4_text":
        assert any(name.endswith(".experts.down_proj") for name in mlp_down_parameters)
        assert any(
            name.endswith(".mlp.down_proj.weight") for name in mlp_down_parameters
        )

    canonical_by_id = {
        id(parameter): name for name, parameter in model.named_parameters()
    }

    routers = [
        (name, module)
        for name, module in model.named_modules()
        if _is_router_module(module)
    ]
    experts = [
        (name, module)
        for name, module in model.named_modules()
        if _is_experts_module(module)
    ]

    assert routers, f"No router recognized in {type(model).__name__}"
    assert experts, f"No expert container recognized in {type(model).__name__}"

    # This path-based check is deliberately independent of class-name parsing.
    expert_parameter_names = {
        name for name in canonical_by_id.values() if EXPERT_PATH_RE.search(name)
    }
    assert expert_parameter_names
    for parameter_name in expert_parameter_names:
        attributes = infos[parameter_name].attributes
        assert isinstance(attributes, TransformerParameterAttributes)
        assert attributes.is_expert

    n_expert_matrices = 0
    for _, expert_module in experts:
        for _, parameter in expert_module.named_parameters(recurse=False):
            if parameter.ndim < 2:
                continue
            parameter_name = canonical_by_id[id(parameter)]
            info = infos[parameter_name]
            assert info.physical_role is PhysicalRole.LINEAR
            assert isinstance(info.attributes, TransformerParameterAttributes)
            assert info.attributes.in_transformer_block
            assert info.attributes.is_expert
            assert not info.attributes.is_router
            n_expert_matrices += 1
    assert n_expert_matrices > 0

    # Recursive ownership catches nested projections such as Gemma4's
    # router.proj.weight as well as direct router tensors in GPT-OSS and Qwen.
    router_parameter_ids = {
        id(parameter)
        for _, router in routers
        for parameter in router.parameters(recurse=True)
    }
    assert router_parameter_ids
    for parameter_id in router_parameter_ids:
        parameter_name = canonical_by_id[parameter_id]
        attributes = infos[parameter_name].attributes
        assert isinstance(attributes, TransformerParameterAttributes)
        assert attributes.is_router
        assert attributes.in_transformer_block
