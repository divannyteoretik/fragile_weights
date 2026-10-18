from __future__ import annotations

import enum
from dataclasses import dataclass

import torch
from torch import nn
from transformers.models.gemma.modeling_gemma import GemmaRMSNorm
from transformers.models.gemma2.modeling_gemma2 import Gemma2RMSNorm
from transformers.models.gemma3.modeling_gemma3 import Gemma3RMSNorm
from transformers.models.gpt_oss.modeling_gpt_oss import (
    GptOssRMSNorm,
)
from transformers.models.llama.modeling_llama import LlamaRMSNorm
from transformers.models.mistral.modeling_mistral import MistralRMSNorm
from transformers.models.mixtral.modeling_mixtral import MixtralRMSNorm
from transformers.models.phi3.modeling_phi3 import Phi3RMSNorm
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm
from transformers.models.smollm3.modeling_smollm3 import SmolLM3RMSNorm

from fragile_weights.common.util import log

# gpt2 and opt use nn.LayerNorm
NORM_CLASSES = (
    nn.LayerNorm,
    GemmaRMSNorm,
    Gemma2RMSNorm,
    Gemma3RMSNorm,
    Phi3RMSNorm,
    LlamaRMSNorm,
    # olmo uses F.layer_norm without weights, so we can't hook it
    # https://github.com/huggingface/transformers/blob/main/src/transformers/models/olmo/modeling_olmo.py#L34
    # OlmoLayerNorm,
    Qwen3RMSNorm,
    MistralRMSNorm,
    MixtralRMSNorm,
    SmolLM3RMSNorm,
    GptOssRMSNorm,
)


class LALayerType(enum.Flag):
    _UNUSED = enum.auto()
    MLP_DOWN = enum.auto()
    MLP_UP = enum.auto()
    MLP_GATE = enum.auto()

    ATTN_OUT = enum.auto()

    ATTN_V = enum.auto()
    ATTN_K = enum.auto()
    ATTN_Q = enum.auto()

    INPUT_NORM = enum.auto()
    POST_ATTN_NORM = enum.auto()
    PRE_FEEDFORWARD_NORM = enum.auto()
    POST_FEEDFORWARD_NORM = enum.auto()
    K_NORM = enum.auto()
    Q_NORM = enum.auto()
    MOE_GATE = enum.auto()

    EMBED = enum.auto()
    LM_HEAD = enum.auto()


@dataclass
class SingleLargeActivationInfo:
    # Used for accessing activations in the model: it's passed to WeightInfo,
    # and then used in ModelWrapper.transform_weights
    layer_name: str

    # Used to filter repeated activations. Necessary when multiple layers are fused into
    # one (e.g., kqv_proj)
    # Also might be used for accessing activations on serialized experiment data
    # (i.e., for plots)
    layer_type: LALayerType | str
    block_idx: int

    # index in the LALayerData (e.g.,
    # model_blocks_data[0].layers[LALayerType.MLP_DOWN].tensors['weight'])
    # WARNING: it can't be used for accessing activations in the original model tensor
    # (e.g., '0.mlp.down_proj'). We have to add offset to get the index in the
    # original model tensor.
    idx: tuple[int, ...]

    value: float

    offset: int = 0

    weights: torch.Tensor | None = None
    bias: torch.Tensor | None = None
    inputs: torch.Tensor | None = None

    weights_transposed: bool = True  # false for gpt2 (and for all conv1d layers?)

    is_one_dimensional_weight: bool = (
        False  # true for layernorms, false for linear layers
    )

    expert_block_idx: int | None = None  # only for moe layers

    # if we have 20 tokens, then token_dim is
    # `1` for activations.shape = [1, 20, 1024]
    # `-1` for activations.shape = [1, 4, 20, 1024]
    # we use this field tocheck whether we have max activation on the first token:
    # For example, if we saved max activation and its index is [0, 19, 1023] and
    # token_dim is `1`, then we have max activation on the 20th token (idx = 19)
    token_dim: int | None = None

    def __post_init__(self):
        self.idx = tuple(self.idx)

    def __str__(self):
        return (
            f"LargeActivationInfo(layer_name={self.layer_name}, "
            f"layer_type={self.layer_type}, value={self.value}, idx={self.idx}, "
            f"weights_transposed={self.weights_transposed})"
        )

    def __repr__(self):
        return self.__str__()

    def get_full_weight_index(self, idx_k):
        if self.is_one_dimensional_weight:
            # TODO? assert that idx_k == self.idx[-1]
            return idx_k
        idx_k = int(idx_k)
        idx_j = int(self.idx[-1] + self.offset)
        idx = (idx_k, idx_j)
        if self.weights_transposed:
            idx = (idx_j, idx_k)
        return idx

    def get_bias_index(self):
        return self.idx[-1] + self.offset

    # examples:
    # inputs = [-2000, -40, 20, 0]
    # weights = [1,      1,  1, 1]
    # result: {0: 2000, 1:20}
    #
    # inputs = [-2000, -20, 20, 0, 0, 0, 0, 0]
    # weights = [1,      1,  1, 1, 0, 0, 0, 0]
    # result: {0: 2000} # the rest weights balance each other out
    # WARNING: I'm not sure that having 20 instead of 40 in the
    # first example is a good idea

    # TODO: make a more general mechanism: get weights with all influences
    # (not influences until we reach 0), including negative influences.
    # Then, add functions for taking only influences until we reach 0,
    # or only positive influences, or influences until the activation reaches
    # some threshold (including negative), and so on.
    # TODO: logically, it should be placed in w_selection_algorithms.py
    def get_weights_by_influence(self, get_biases=True):
        inputs = self.inputs
        weights = self.weights
        bias = self.bias if self.bias is not None else 0
        if inputs is None or weights is None:
            raise ValueError(
                f"{self.layer_name}: captured inputs and weights are required"
            )
        assert inputs.shape == weights.shape, (
            f"inputs.shape: {inputs.shape}, weights.shape: {weights.shape}"
        )
        inputs = inputs.flatten()
        weights = weights.flatten()
        weights_influence = {}

        if self.is_one_dimensional_weight:
            # handling layernorm
            # it's something like `output = fn(input) * weight`
            # so if we have a large activation at output[la_idx] we have
            # to remove single weight at la_idx
            log.info(f"la: {self}")
            res = [
                WeightInfo(
                    layer_name=self.layer_name,
                    type="weight",
                    idx=self.get_full_weight_index(self.idx[-1]),
                    activation_value=float(self.value),
                    weight_value=weights[self.idx[-1]].detach().cpu(),
                    influence=float(self.value),
                    activation_idx=self.idx,
                )
            ]
            if get_biases and self.bias is not None:
                log.info(f"bias in norm {self.layer_name}: {self.bias}")
                res.append(
                    WeightInfo(
                        layer_name=self.layer_name,
                        type="bias",
                        idx=self.get_bias_index(),
                        activation_value=float(self.value),
                        weight_value=self.bias.detach().cpu(),
                        influence=abs(float(self.bias)),
                        activation_idx=self.idx,
                    )
                )
            return res

        out_summands = inputs.flatten() * weights.flatten()
        out = torch.sum(out_summands)

        out_with_bias = out + bias
        # Sometimes the difference is quite large (e.g., 0.03) but usually it's
        # smaller than 1e-3.
        # 1e-1 should be fine since it's unlikely that we have all computed values
        # so close when we have errors like using wrong columns/rows.
        # WARNING: norms are computed differently, we simply don't check them
        # WARNING: this check fails when models are converted from fp32 to some
        # low-precision type (even fp16)
        # assert np.abs(out_with_bias - self.value) < 1e-1, (
        #     f"la: {self}; {out_with_bias=}; {out=}; {bias=}"
        # )
        log.info(f"la: {self}; {out_with_bias=}; {out=}; {bias=}")

        # if (bias == 0) or (bias is None) we set bias_has_same_sign_as_output to False
        bias_has_same_sign_as_output = (out_with_bias < 0 and bias < 0) or (
            out_with_bias > 0 and bias > 0
        )
        log.debug(f"bias has same sign as output: {bias_has_same_sign_as_output}")

        # We always have influences from negative to positive
        if out_with_bias < 0:
            out_summands = -out_summands

        out_summands_idxs = torch.argsort(out_summands)
        out_summands_sorted = out_summands[out_summands_idxs]
        # print("out_summands_sorted: ", out_summands_sorted[-10:])

        # We ignore negative influences, and save only positive ones
        cur_out_sum = 0
        for i, summand in enumerate(out_summands_sorted):
            if cur_out_sum + summand > 0:
                if cur_out_sum < 0:
                    weights_influence[out_summands_idxs[i]] = cur_out_sum + summand
                else:
                    weights_influence[out_summands_idxs[i]] = summand
            cur_out_sum += summand

        weights_influence = {int(k): float(v) for k, v in weights_influence.items()}
        res = []
        for k, influence in weights_influence.items():
            idx = self.get_full_weight_index(k)
            weight_info = WeightInfo(
                layer_name=self.layer_name,
                type="weight",
                idx=idx,
                activation_value=float(self.value),
                weight_value=weights[k].detach().cpu(),
                influence=float(influence),
                activation_idx=self.idx,
            )
            res.append(weight_info)

        if get_biases and self.bias is not None and bias_has_same_sign_as_output:
            if self.bias.numel() > 1:
                log.info(
                    f"bias shape: {self.bias.shape}, "
                    f"bias index: {self.get_bias_index()}"
                )
                bias_value = self.bias[self.get_bias_index()]
            else:
                bias_value = self.bias
            bias_info = WeightInfo(
                layer_name=self.layer_name,
                type="bias",
                idx=self.get_bias_index(),
                activation_value=float(self.value),
                weight_value=bias_value,
                influence=abs(float(bias_value)),
                activation_idx=self.idx,
            )
            res.append(bias_info)

        res.sort(
            key=lambda x: x.influence if x.influence is not None else 0.0,
            reverse=True,
        )
        return res


@dataclass
class TransformerBlockActivationValue:
    """One ranked max-|activation| value from a transformer-block layer."""

    value: float
    index: tuple[int, ...]
    layer_name: str
    layer_type: str
    block_idx: int
    expert_block_idx: int | None = None


@dataclass
class ActivationInfo:
    large_activations: list[SingleLargeActivationInfo]
    activation_layers: dict

    # absmax-over-tokens for every hooked sublayer, used by the
    # gradient-vs-large-activation cross-check (fragile_grads.py).
    # Each entry corresponds to one LALayerData (one sublayer of a fused
    # layer, or the whole layer for non-fused ones) and contains:
    #   layer_name: str          (e.g., "0.self_attn.qkv_proj")
    #   block_idx: int
    #   layer_type: str          (LALayerType.name)
    #   expert_block_idx: int | None
    #   weights_transposed: bool
    #   offset: int              (offset along the activation's last dim
    #                              within the full fused output)
    #   absmax: torch.Tensor     (shape [hidden_in_sublayer])
    # Defaults to None so existing pipelines that don't compute it serialize
    # cheaply.
    absmax_per_channel: list | None = None

    # Ranked independently of the layer selection used to choose removable weights.
    transformer_block_topk: list[TransformerBlockActivationValue] | None = None


@dataclass
class WeightInfo:
    layer_name: str  # e.g., "0.mlp.down_proj"
    activation_idx: tuple[int, ...]  # to count affected activations
    type: str  # 'weight' or 'bias'
    idx: tuple[int, int] | int
    activation_value: torch.Tensor | float
    weight_value: torch.Tensor
    influence: float | None = None
    is_nonblock_weight: bool = (
        False  # if True, the weight is outside of transfomer blocks
    )

    def __post_init__(self):
        self.activation_idx = tuple(self.activation_idx)


# We get an aray of InferenceInfo as a result of one experiment
# If we remove weights once during an experiment, we get an array with a single
# InferenceInfo element
# We keep only (new) weights removed in this iteration, without weights removed
# in previous iterations
@dataclass
class InferenceInfo:
    input_tokens: list[int] | list[list[int]]
    eval_results: dict
    cumulative_time_taken: float
    weights_removed: list[WeightInfo]
    activation_info: ActivationInfo
    iteration: int | None = None

    # set of (layer_name, activation_idx) tuples
    # we keep (layer_name, idx) without values and other LA info so we
    # can intersect all sets and get the total number of modified activations.
    # We can get modified activations with all info via filtering
    # activation_info.large_activations
    # We don't set this field when we randomize weights, because when we
    # change weight idx the activation idx might change, too.
    modified_activations: set[tuple[str, tuple]] | None = None
