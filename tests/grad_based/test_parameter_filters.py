import pytest
import torch.nn as nn
from transformers import (
    AutoModelForCausalLM,
    DeiTConfig,
    DeiTForImageClassification,
    GPT2Config,
    LlamaConfig,
    OPTConfig,
    ResNetConfig,
    ResNetForImageClassification,
)
from transformers.pytorch_utils import Conv1D

from fragile_weights.grad_based.base.parameter_filters import (
    FILTERS,
    ConvNetParameterAttributes,
    ModuleRole,
    ParameterInfo,
    ParamFilter,
    PhysicalRole,
    TransformerParameterAttributes,
    get_module_role,
    get_parameter_infos,
)


class TiedLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(11, 4)
        self.proj = nn.Linear(4, 4, bias=False)
        self.lm_head = nn.Linear(4, 11, bias=False)
        self.lm_head.weight = self.embed.weight

    def get_output_embeddings(self):
        return self.lm_head


def test_head_role_uses_name_or_output_module_identity():
    head = nn.Linear(4, 11, bias=False)
    assert get_module_role(head, "decoder.lm_head") is ModuleRole.HEAD
    assert get_module_role(head, "output", head) is ModuleRole.HEAD


def test_linear_role_includes_torch_linear_and_gpt2_conv1d():
    assert get_module_role(nn.Linear(4, 4), "proj") is ModuleRole.LINEAR
    assert get_module_role(Conv1D(4, 4), "c_proj") is ModuleRole.LINEAR


def test_conv_parameter_info_contains_convnet_attributes():
    model = nn.Sequential(nn.Conv2d(4, 8, kernel_size=1, groups=1, bias=False))
    info = get_parameter_infos(model)["0.weight"]

    assert info.physical_role is PhysicalRole.CONV
    assert isinstance(info.attributes, ConvNetParameterAttributes)
    assert info.attributes.is_pointwise
    assert not info.attributes.is_depthwise
    assert ParameterInfo.from_serializable(info.to_serializable()) == info


def test_all_conv_filter_selects_only_convolution_parameters():
    model = nn.Sequential(
        nn.Conv2d(3, 8, kernel_size=3),
        nn.BatchNorm2d(8),
        nn.Flatten(),
        nn.Linear(8, 2),
    )

    assert FILTERS["all_conv"].resolve(model) == ("0.weight", "0.bias")


def test_all_norms_filter_selects_batch_norm_parameters():
    model = nn.Sequential(nn.Conv2d(3, 8, kernel_size=3), nn.BatchNorm2d(8))

    assert FILTERS["all_norms"].resolve(model) == ("1.weight", "1.bias")


def test_linear_conv_no_bias_excludes_norms_and_biases():
    model = nn.Sequential(
        nn.Conv2d(3, 8, kernel_size=3),
        nn.BatchNorm2d(8),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(8, 2),
    )

    assert FILTERS["linear_conv_no_bias"].resolve(model) == (
        "0.weight",
        "4.weight",
    )


def test_resnet_block_conv_filter_excludes_stem_norms_and_classifier():
    config = ResNetConfig(
        embedding_size=8,
        hidden_sizes=[8, 16],
        depths=[1, 1],
        layer_type="basic",
        num_labels=3,
    )
    model = ResNetForImageClassification(config)

    selected = FILTERS["resnet_block_conv_no_bias"].resolve(model)

    assert len(selected) == 5
    assert all(".encoder.stages." in name for name in selected)
    assert all(name.endswith(".convolution.weight") for name in selected)
    assert not any("embedder" in name for name in selected)
    assert not any("classifier" in name for name in selected)
    assert set(selected) < set(FILTERS["linear_conv_no_bias"].resolve(model))


def test_named_filter_can_be_inverted_from_config():
    model = nn.Sequential(nn.Conv2d(3, 8, kernel_size=3), nn.BatchNorm2d(8))
    param_filter = ParamFilter.from_config(
        {"filter": "all_norms", "filter_inverse": True}
    )

    assert param_filter.inverse
    assert param_filter.resolve(model) == ("0.weight", "0.bias")


def test_exclude_regex_is_applied_after_named_filter_and_inverse():
    model = nn.Sequential(nn.Conv2d(3, 8, kernel_size=3), nn.BatchNorm2d(8))

    norms = ParamFilter.from_config(
        {"filter": "all_norms", "exclude_regex": r"\.bias$"}
    )
    inverse = ParamFilter.from_config(
        {
            "filter": "all_norms",
            "filter_inverse": True,
            "exclude_regex": r"\.bias$",
        }
    )

    assert norms.resolve(model) == ("1.weight",)
    assert inverse.resolve(model) == ("0.weight",)


def test_tied_linear_filter_returns_the_canonical_parameter_name():
    model = TiedLM()
    canonical = dict(model.named_parameters())
    head_filter = ParamFilter(
        "head", roles=[PhysicalRole.LINEAR], param_regex=r"lm_head"
    )

    assert model.embed.weight is model.lm_head.weight
    assert "embed.weight" in canonical
    assert "lm_head.weight" not in canonical
    assert head_filter.resolve(model) == ("embed.weight",)
    assert ParamFilter("all", exclude_regex=r"lm_head").resolve(model) == (
        "proj.weight",
    )

    info = get_parameter_infos(model)["embed.weight"]
    assert info.physical_role is PhysicalRole.EMBEDDING
    assert info.shape == (11, 4)
    assert info.numel == 44


@pytest.mark.parametrize(
    "config",
    [
        GPT2Config(
            n_layer=2,
            n_head=2,
            n_embd=16,
            n_positions=32,
            vocab_size=64,
        ),
        LlamaConfig(
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            hidden_size=16,
            intermediate_size=32,
            vocab_size=64,
        ),
        OPTConfig(
            num_hidden_layers=2,
            num_attention_heads=2,
            hidden_size=16,
            ffn_dim=32,
            max_position_embeddings=32,
            vocab_size=64,
        ),
    ],
    ids=["gpt2", "llama", "opt"],
)
def test_transformer_block_filter_selects_most_but_not_all_parameters(config):
    model = AutoModelForCausalLM.from_config(config)

    all_parameters = set(FILTERS["all"].resolve(model))

    n_total_elements = sum(p.numel() for p in model.parameters())
    n_filter_all_elements = 0
    for parameter_name in FILTERS["all"].resolve(model):
        parameter = dict(model.named_parameters())[parameter_name]
        n_filter_all_elements += parameter.numel()
    assert n_filter_all_elements == n_total_elements

    block_parameters = set(FILTERS["transformer_block"].resolve(model))
    mlp_down_parameters = set(FILTERS["mlp_down"].resolve(model))
    block_linear_parameters = set(
        FILTERS["transformer_block_linear_no_bias"].resolve(model)
    )

    assert block_parameters <= all_parameters
    assert block_linear_parameters
    assert block_linear_parameters <= block_parameters
    assert all(not name.endswith(".bias") for name in block_linear_parameters)
    assert mlp_down_parameters
    assert mlp_down_parameters <= block_linear_parameters
    assert len(mlp_down_parameters) == config.num_hidden_layers
    assert all(name.endswith(".weight") for name in mlp_down_parameters)

    parameter_infos = get_parameter_infos(model)
    block_info = parameter_infos[next(iter(block_parameters))]
    assert isinstance(block_info.attributes, TransformerParameterAttributes)
    assert block_info.attributes.in_transformer_block
    assert ParameterInfo.from_serializable(block_info.to_serializable()) == block_info

    selected_fraction = len(block_parameters) / len(all_parameters)
    assert 0.5 < selected_fraction < 1.0, (
        f"{type(model).__name__}: transformer-block filter selected "
        f"{len(block_parameters)}/{len(all_parameters)} parameter tensors "
        f"({selected_fraction:.1%})"
    )


def test_deit_filters_select_mlp_down_and_block_linear_weights():
    config = DeiTConfig(
        num_hidden_layers=2,
        num_attention_heads=2,
        hidden_size=16,
        intermediate_size=32,
        image_size=16,
        patch_size=8,
        num_labels=3,
    )
    model = DeiTForImageClassification(config)

    block_parameters = set(FILTERS["transformer_block"].resolve(model))
    block_linear_parameters = set(
        FILTERS["transformer_block_linear_no_bias"].resolve(model)
    )
    mlp_down_parameters = set(FILTERS["mlp_down"].resolve(model))

    assert block_linear_parameters <= block_parameters
    assert mlp_down_parameters <= block_linear_parameters
    assert len(mlp_down_parameters) == config.num_hidden_layers
    assert all(
        name.endswith((".fc2.weight", ".output.dense.weight"))
        for name in mlp_down_parameters
    )
