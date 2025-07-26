import os
import numpy as np
import enum

import copy
import time
import torch
import torch.nn as nn
from dataclasses import dataclass

from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import pytorch_utils
from transformers.models.gemma3.modeling_gemma3 import Gemma3RMSNorm
from transformers.models.gemma2.modeling_gemma2 import Gemma2RMSNorm
from transformers.models.gemma.modeling_gemma import GemmaRMSNorm

from transformers.models.phi3.modeling_phi3 import Phi3RMSNorm
from transformers.models.llama.modeling_llama import LlamaRMSNorm
from transformers.models.olmo.modeling_olmo import OlmoLayerNorm
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm
from transformers.models.mistral.modeling_mistral import MistralRMSNorm
from transformers.models.mixtral.modeling_mixtral import MixtralRMSNorm

# from transformers.models.smollm3.modeling_smollm3 import SmolLM3RMSNorm

import util

# gpt and opt use nn.LayerNorm
NORM_CLASSES = (
    nn.LayerNorm,
    GemmaRMSNorm,
    Gemma2RMSNorm,
    Gemma3RMSNorm,
    Phi3RMSNorm,
    LlamaRMSNorm,
    OlmoLayerNorm,
    Qwen3RMSNorm,
    MistralRMSNorm,
    MixtralRMSNorm,
    # SmolLM3RMSNorm,
)

from util import log

DUMP_DIR = "INFERENCE_DUMP"


SAVE_MAXTOKEN_DATA_ONLY = True


# It would be nice to have an arbitrary function (as an argument to get_activations_info)
# that would get all activations and return a list of layer idxs or layer names to process
# It would require storing all activations, and it might be really expensive for large models
# So, for now, let's simplify the problem and set layers explicitly instead.


# TODO: handle MLP_UP_PROJ_AND_GATE_SAME_ACTIVATION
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

    # TODO:
    # find the argmax(abs(up*gate)) activation, and remove the corresponding weights
    # from up and gate
    # MLP_UP_AND_GATE_SAME_ACTIVATION = enum.auto()

    # find argmax(abs(norm(out))) and remove the corresponding weights
    # from out
    # ATTN_OUT_VIA_NORM = enum.auto()


# skip - don't work with that layer
# hook - work with that layer
class BlockSelectionType(enum.Enum):
    SKIP = enum.auto()
    HOOK = enum.auto()


# idxs might be negative, in which case we take layers from the end of the model
# this class represent 'blocks' that we iterate over in the get_activations_info
# function.
@dataclass
class BlockSelection:
    idxs: list[int]
    type: BlockSelectionType | None = None


class ModelWrapper:
    # We define map in "reverse" way (original layer name -> layer types)
    # so we have order in cases when multiple layers are joined together
    # We could define it like a usual dict in (layer type -> original layer name),
    # and then compute "reverse" array as below, but we still would need to define
    # the layers order ([k,q,v] or [up, gate]) in this case.
    #
    # Each LALayerType value MUST be present at most once in each model
    # Otherwise, we can't build NET_LAYER_MAP from REVERSE_NET_LAYER_MAP
    REVERSE_NET_LAYER_MAP = {
        "gpt2": {
            # attn k/q/v are fused into one layer
            # https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt2/modeling_gpt2.py
            "attn.c_attn": [LALayerType.ATTN_Q, LALayerType.ATTN_K, LALayerType.ATTN_V],
            "attn.c_proj": [LALayerType.ATTN_OUT],
            "mlp.c_fc": [LALayerType.MLP_UP],
            "mlp.c_proj": [LALayerType.MLP_DOWN],
            "ln_1": [LALayerType.INPUT_NORM],
            "ln_2": [LALayerType.POST_ATTN_NORM],
        },
        "opt": {
            "self_attn.q_proj": [LALayerType.ATTN_Q],
            "self_attn.k_proj": [LALayerType.ATTN_K],
            "self_attn.v_proj": [LALayerType.ATTN_V],
            "self_attn.out_proj": [LALayerType.ATTN_OUT],
            "self_attn_layer_norm": [LALayerType.POST_ATTN_NORM],
            "final_layer_norm": [
                LALayerType.POST_FEEDFORWARD_NORM
            ],  # TODO: check if it's correct
            "fc1": [LALayerType.MLP_UP],
            "fc2": [LALayerType.MLP_DOWN],
        },
        # smollm2, llama, mistral, gemma, qwen, olmo
        "llama": {
            "self_attn.k_proj": [LALayerType.ATTN_K],
            "self_attn.q_proj": [LALayerType.ATTN_Q],
            "self_attn.v_proj": [LALayerType.ATTN_V],
            "self_attn.o_proj": [LALayerType.ATTN_OUT],
            "post_attention_layernorm": [LALayerType.POST_ATTN_NORM],
            "input_layernorm": [LALayerType.INPUT_NORM],
            "mlp.up_proj": [LALayerType.MLP_UP],
            "mlp.gate_proj": [LALayerType.MLP_GATE],
            "mlp.down_proj": [LALayerType.MLP_DOWN],
        },
    }
    REVERSE_NET_LAYER_MAP["gemma"] = copy.deepcopy(REVERSE_NET_LAYER_MAP["llama"])

    REVERSE_NET_LAYER_MAP["gemma3_text"] = copy.deepcopy(REVERSE_NET_LAYER_MAP["llama"])
    REVERSE_NET_LAYER_MAP["gemma3_text"]["post_feedforward_layernorm"] = [
        LALayerType.POST_FEEDFORWARD_NORM
    ]
    REVERSE_NET_LAYER_MAP["gemma3_text"]["pre_feedforward_layernorm"] = [
        LALayerType.PRE_FEEDFORWARD_NORM
    ]
    REVERSE_NET_LAYER_MAP["gemma3_text"]["self_attn.k_norm"] = [LALayerType.K_NORM]
    REVERSE_NET_LAYER_MAP["gemma3_text"]["self_attn.q_norm"] = [LALayerType.Q_NORM]

    REVERSE_NET_LAYER_MAP["qwen3"] = copy.deepcopy(REVERSE_NET_LAYER_MAP["llama"])
    REVERSE_NET_LAYER_MAP["qwen3"]["self_attn.k_norm"] = [LALayerType.K_NORM]
    REVERSE_NET_LAYER_MAP["qwen3"]["self_attn.q_norm"] = [LALayerType.Q_NORM]

    REVERSE_NET_LAYER_MAP["olmo"] = copy.deepcopy(REVERSE_NET_LAYER_MAP["llama"])
    REVERSE_NET_LAYER_MAP["mistral"] = copy.deepcopy(REVERSE_NET_LAYER_MAP["llama"])
    REVERSE_NET_LAYER_MAP["smollm3"] = copy.deepcopy(REVERSE_NET_LAYER_MAP["llama"])
    # TODO: handle phi3:
    # gate, up_states = gate_up_proj_out.chunk(2, dim=-1)
    # up_states = up_states * gate
    # la_arr = get_large_activation_fn(up_states)
    # weights[:, 0 : shape[-1] / 2] - gate
    # weights[:, shape[-1] / 2 :] - up
    # https://github.com/huggingface/transformers/blob/main/src/transformers/models/phi3/modeling_phi3.py#L60
    REVERSE_NET_LAYER_MAP["phi3"] = copy.deepcopy(REVERSE_NET_LAYER_MAP["llama"])
    del REVERSE_NET_LAYER_MAP["phi3"]["mlp.gate_proj"]
    del REVERSE_NET_LAYER_MAP["phi3"]["mlp.up_proj"]
    del REVERSE_NET_LAYER_MAP["phi3"]["self_attn.k_proj"]
    del REVERSE_NET_LAYER_MAP["phi3"]["self_attn.q_proj"]
    del REVERSE_NET_LAYER_MAP["phi3"]["self_attn.v_proj"]
    REVERSE_NET_LAYER_MAP["phi3"]["mlp.gate_up_proj"] = [
        LALayerType.MLP_UP,
        LALayerType.MLP_GATE,
    ]
    REVERSE_NET_LAYER_MAP["phi3"]["self_attn.qkv_proj"] = [
        LALayerType.ATTN_Q,
        LALayerType.ATTN_K,
        LALayerType.ATTN_V,
    ]

    def __init__(self, model):
        self._model_original = model
        self.model_type = str(model.config.model_type)

        self.blocks = None
        self.init_model_info()

        log.info(f"n_blocks: {len(self.blocks)}")

    def init_model_info(self):
        model = self._model_original
        log.info(f"model.device: {model.device}")
        log.info(f"Model type: {type(model)}")

        if hasattr(model, "_original_module"):  # Handle device_map="auto"
            log.info("Found _original_module, unwrapping...")
            model = model._model_original

        if hasattr(model, "transformer"):  # GPT-2 style
            log.info("Detected GPT-2 style architecture?")
            self.blocks = model.transformer.h
        elif hasattr(model, "model") and hasattr(model.model, "layers"):  # Llama style
            log.info("Detected Llama style architecture")
            self.blocks = model.model.layers
        elif hasattr(model, "model") and hasattr(model.model, "decoder"):  # OPT style
            log.info("Detected OPT style architecture")
            self.blocks = model.model.decoder.layers
        else:
            log.info("Model structure:")
            if hasattr(model, "model"):
                log.info("- Has 'model' attribute")
                log.info(f"  - model type: {type(model.model)}")
                # log.info(f"  - model attributes: {dir(model.model)}")
            raise ValueError("Unsupported model architecture")

        self.model = model
        self.reverse_layer_map = self.REVERSE_NET_LAYER_MAP[self.model_type]
        self.layer_map = {}
        for layer_name, layer_type_arr in self.reverse_layer_map.items():
            for layer_type in layer_type_arr:
                self.layer_map[layer_type] = layer_name
        log.info(f"layer_map: {self.layer_map}")

    def get_layer_by_name(self, layer_name: str, base_block=None):
        layer = self.blocks if base_block is None else base_block
        attrs = layer_name.split(".")
        for attr in attrs:
            if attr.isdigit():
                layer = layer[int(attr)]
            else:
                layer = getattr(layer, attr)
        return layer


@dataclass
class LALayersConfig:
    layer_type: LALayerType
    block_selection: BlockSelection

    # WARNING: this function modifies the layer_selection object in place
    def get_blocks_to_hook(self, n_blocks):
        n_blocks = n_blocks
        blocks_to_hook = set(range(n_blocks))
        blocks_to_skip = set()

        def maybe_convert_idx_to_positive(idx):
            if idx < 0:
                return idx + n_blocks
            return idx

        if self.block_selection is None or self.block_selection.idxs is None:
            self.block_selection = BlockSelection(
                idxs=list(range(n_blocks)), type=BlockSelectionType.HOOK
            )
        idxs = self.block_selection.idxs
        idxs = [*map(maybe_convert_idx_to_positive, idxs)]
        self.block_selection.idxs = idxs
        if self.block_selection.type == BlockSelectionType.SKIP:
            blocks_to_skip = set(self.block_selection.idxs)
        if self.block_selection.type == BlockSelectionType.HOOK:
            blocks_to_hook = set(self.block_selection.idxs)

        blocks_to_hook = blocks_to_hook - blocks_to_skip
        return blocks_to_hook

    # def get_layers_to_hook(self, model_wrapper: ModelWrapper):
    #     res = []
    #     for l_type in LALayerType:
    #         if l_type in self.layer_type:
    #             res.append(model_wrapper.layer_map.get(l_type, None))
    #     return set([v for v in res if v is not None])


@dataclass
class SingleLargeActivationInfo:
    layer_name: str
    idx: list[int]
    value: float
    weights: torch.Tensor | None = None
    bias: torch.Tensor | None = None
    inputs: torch.Tensor | None = None
    weights_transposed: bool = True  # false for gpt2 (and for all conv1d layers?)
    offset: int = 0
    one_dimensional_weight: bool = False

    def __str__(self):
        return f"LargeActivationInfo(layer_name={self.layer_name}, value={self.value}, idx={self.idx}, weights_transposed={self.weights_transposed})"

    def __repr__(self):
        return self.__str__()

    def get_full_weight_index(self, idx_k):
        if self.one_dimensional_weight:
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
    def get_weights_by_influence(self):
        inputs = self.inputs
        weights = self.weights
        bias = self.bias if self.bias is not None else 0
        assert inputs.shape == weights.shape, (
            f"inputs.shape: {inputs.shape}, weights.shape: {weights.shape}"
        )
        inputs = inputs.flatten()
        weights = weights.flatten()
        weights_influence = {}

        if not self.one_dimensional_weight:
            out_summands = inputs.flatten() * weights.flatten()
        else:
            # handling layernorm
            # it's something like `output = fn(input) * weight`
            # so if we have a large activation at output[la_idx] we have to remove single weight
            # at la_idx
            res = [
                WeightInfo(
                    layer_name=self.layer_name,
                    type="weight",
                    idx=self.get_full_weight_index(self.idx[-1]),
                    activation_value=float(self.value),
                    weight_value=self.weights[self.idx[-1]].detach().cpu(),
                    influence=float(self.value),
                )
            ]
            if self.bias is not None:
                log.info(f"bias in norm {self.layer_name}: {self.bias}")
                res.append(
                    WeightInfo(
                        layer_name=self.layer_name,
                        type="bias",
                        idx=self.get_bias_index(),
                        activation_value=float(self.value),
                        weight_value=self.bias,
                        influence=abs(float(self.bias)),
                    )
                )
            return res

        out = torch.sum(out_summands)

        out_with_bias = out + bias
        # Sometimes the difference is quite large (e.g., 0.03) but usually it's smaller than 1e-3
        # 1e-1 should be fine since it's unlikely that we have all computed values so close when we
        # have errors like using wrong columns/rows.
        # WARNING: norms are computed differently, we simply don't check them
        # WARNING: this check fails when models are converted from fp32 to some low-precision type
        # (even fp16)
        # assert np.abs(out_with_bias - self.value) < 1e-1, (
        #     f"la: {self}; out_with_bias: {out_with_bias}; out: {out}; bias: {self.bias}"
        # )
        log.info(
            f"la: {self}; out_with_bias: {out_with_bias}; out: {out}; bias: {self.bias}"
        )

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
                weight_value=self.weights[k].detach().cpu(),
                influence=float(influence),
            )
            res.append(weight_info)

        if self.bias and bias_has_same_sign_as_output:
            if self.bias.numel() > 1:
                log.info(
                    f"================================================== bias shape: {self.bias.shape}, bias index: {self.get_bias_index()}"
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
            )
            res.append(bias_info)

        res.sort(key=lambda x: x.influence, reverse=True)
        # TODO: add filtering out weights with small influences, or leaving some
        # small total influence (i.e., if we remove weights, the activation still has some small
        # nonzero value).
        # Maybe it's better to have a separate function for this, so we can combine it with
        # selection algorithms (topk/zeroing)
        # res = [x for x in res if x.influence > 0.05]
        return res


@dataclass
class ActivationInfo:
    large_activations: list[SingleLargeActivationInfo]

    activation_layers: dict


@dataclass
class WeightInfo:
    layer_name: str
    type: str  # 'weight' or 'bias'
    idx: tuple[int, int] | int
    activation_value: torch.Tensor
    weight_value: torch.Tensor
    influence: float | None = None
    # full_weight_shape: tuple[int, int] | None = None


# I would like to have the following as a result of one experiment:
# (iteration, weights_removed, max_activation (or activation histogram), perplexity, cumulative_time_taken)


# We get an aray of InferenceInfo as a result of one experiment
# If we remove weights once during an experiment, we get an array with a single InferenceInfo element
# We keep only (new) weights removed in this iteration, without weights removed in previous iterations
@dataclass
class InferenceInfo:
    input_tokens: list[int]
    perplexity: float  # TODO: replace by eval_results: dict[str, float]
    cumulative_time_taken: float
    weights_removed: list[WeightInfo]
    activation_info: ActivationInfo
    iteration: int | None = None


def transform_weights(
    model_wrapper: ModelWrapper, weightinfo_arr: list[WeightInfo], transform_fn
):
    # Get the correct blocks based on model architecture
    # Handle different model wrapping cases

    max_n_logged_weights = 5
    n_logged_weights = min(len(weightinfo_arr), max_n_logged_weights)
    log.info(
        f"weightinfo_arr (top {n_logged_weights}): {weightinfo_arr[:n_logged_weights]}"
    )

    for weightinfo in weightinfo_arr:
        layer = model_wrapper.get_layer_by_name(weightinfo.layer_name)
        log.debug(f"layer {weightinfo.layer_name}: {layer}")
        log.debug(
            f"layer.weight.shape: {layer.weight.shape}; weightinfo.idx: {weightinfo.idx}"
        )

        with torch.no_grad():
            # WARNING: if you implement something new,
            # check that the model weight and passed weight values are the same
            # before transformation is applied
            # This condition holds only if we collected WeightInfos automatically
            # (they were not created manually with weight values different from the model ones)
            # and the corresponding weights were not modified after we collected WeightInfos
            # log.info(f"weightinfo: {weightinfo}")
            if weightinfo.type == "weight":
                model_weight_value = layer.weight[weightinfo.idx]
            elif weightinfo.type == "bias":
                model_weight_value = layer.bias[weightinfo.idx]
            else:
                raise ValueError(f"Unknown weight type: {weightinfo.type}")

            log.debug(f"model weight value: {model_weight_value}")
            log.debug(f"weight value:       {weightinfo.weight_value}")
            log.debug(f"f(weight value):    {transform_fn(weightinfo.weight_value)}")

            if weightinfo.type == "weight":
                layer.weight[weightinfo.idx] = transform_fn(weightinfo.weight_value)
            elif weightinfo.type == "bias":
                layer.bias[weightinfo.idx] = transform_fn(weightinfo.weight_value)
    # should I return it? I modify the model in place anyway
    return model_wrapper


def remove_weights_from_model(model, weightinfo_arr: list[WeightInfo]):
    log.info(f"removing {len(weightinfo_arr)} weights from model")

    def transform_fn(x):
        return 0

    return transform_weights(model, weightinfo_arr, transform_fn)


def negate_weights(model, weightinfo_arr: list[WeightInfo]):
    log.info(f"negating {len(weightinfo_arr)} weights from model")

    def transform_fn(x):
        return -x

    return transform_weights(model, weightinfo_arr, transform_fn)


def restore_weights_to_model(model, weightinfo_arr: list[WeightInfo]):
    log.info(f"restoring {len(weightinfo_arr)} weights to model")

    def transform_fn(x):
        return x

    return transform_weights(model, weightinfo_arr, transform_fn)


def compute_maxactivation_dynamics(
    model,
    model_inputs,
    get_activation_info_fn,
    get_weights_fn,
    transform_weights_fn=remove_weights_from_model,
    eval_fn=None,
    n_iterations=100,
    # randomize_activations=False,
    # randomize_weights=False,
):
    print("model_inputs: ", model_inputs)

    inference_infos = []
    cumulative_time_taken = 0
    start_time = time.time()
    # removed_weights = []
    if eval_fn is not None:
        perplexity = eval_fn(model)
        print("perplexity: ", perplexity)

    # TODO: should I wrap the model here, or in the get_activations_fn?
    model_wrapper = ModelWrapper(model)

    activation_info = get_activation_info_fn(model_wrapper, model_inputs)
    # working with a single batch only is supported
    input_tokens_as_list = model_inputs["input_ids"][0].tolist()

    inference_infos.append(
        InferenceInfo(
            iteration=0,
            input_tokens=input_tokens_as_list,
            perplexity=perplexity,
            cumulative_time_taken=0,
            weights_removed=[],
            activation_info=activation_info,
        )
    )

    n_weights_removed_total = 0
    for i in range(1, n_iterations + 1):
        print(f"========== Iteration {i} ==========")
        activation_info = get_activation_info_fn(model_wrapper, model_inputs)

        # if randomize_activations:
        #     for la in activation_info.large_activations:
        #         rand_idx = torch.randint(0, la.full_weight_shape[-1], (1,))
        #         la.idx[-1] = rand_idx

        # WARNING: we assume that the first large activation is the max activation
        print("largest activation: ", activation_info.large_activations[0])
        new_weights_to_remove = get_weights_fn(activation_info.large_activations)
        n_weights_removed_total += len(new_weights_to_remove)
        # if randomize_weights:
        #     for wi in new_weights_to_remove:
        #         rand_idx1 = torch.randint(0, wi.full_weight_shape[0], (1,))
        #         rand_idx2 = torch.randint(0, wi.full_weight_shape[1], (1,))
        #         wi.idx = (rand_idx1, rand_idx2)

        transform_weights_fn(model_wrapper, new_weights_to_remove)

        perplexity = None
        if eval_fn is not None:
            perplexity = eval_fn(model_wrapper._model_original)
            print("perplexity: ", perplexity)
        print(f"n_weights_removed_total: {n_weights_removed_total}")
        cumulative_time_taken += time.time() - start_time
        inference_infos.append(
            InferenceInfo(
                iteration=i,
                input_tokens=input_tokens_as_list,
                perplexity=perplexity,
                cumulative_time_taken=cumulative_time_taken,
                weights_removed=new_weights_to_remove,
                activation_info=activation_info,
            )
        )
    print("computed inference_infos")
    return inference_infos


@dataclass
class WBInfo:
    weight: any
    bias: any


def compute_random_dynamics(
    model,
    model_inputs,
    inference_infos: list[InferenceInfo],
    transform_weights_fn=remove_weights_from_model,
    eval_fn=None,
    randomize_first_dim=True,
    randomize_second_dim=True,
    seed=0,
):
    model_wrapper = ModelWrapper(model)

    cumulative_time_taken = 0
    start_time = time.time()

    # the first result without removed weights is the same as the original one
    random_inference_infos = [inference_infos[0]]

    torch.manual_seed(seed)

    for iteration, iinfo in enumerate(inference_infos[1:]):
        print(f"========== Iteration {iteration} ==========")

        la_layer_names = [
            la.layer_name for la in iinfo.activation_info.large_activations
        ]
        wb_shapes = {}
        for la in iinfo.activation_info.large_activations:
            layer = model_wrapper.get_layer_by_name(la.layer_name)
            wb_shapes[la.layer_name] = WBInfo(
                layer.weight.shape, layer.bias.shape if layer.bias is not None else None
            )

        n_wb_removed_dict = {l_name: WBInfo(0, 0) for l_name in la_layer_names}
        for wi in iinfo.weights_removed:
            current_value = getattr(n_wb_removed_dict[wi.layer_name], wi.type)
            setattr(n_wb_removed_dict[wi.layer_name], wi.type, current_value + 1)

        n_total_weights_removed = len(iinfo.weights_removed)

        wb_random_idxs = {l_name: WBInfo(0, 0) for l_name in la_layer_names}
        for l_name in la_layer_names:
            n_wb_removed = n_wb_removed_dict[l_name]
            if n_wb_removed.weight > 0:
                w1_max_idx = wb_shapes[l_name].weight[0]
                w1_idxs = np.random.randint(0, w1_max_idx, (n_wb_removed.weight,))
                if len(wb_shapes[l_name].weight) > 1:
                    w2_max_idx = wb_shapes[l_name].weight[1]
                    w2_idxs = np.random.randint(0, w2_max_idx, (n_wb_removed.weight,))
                    wb_random_idxs[l_name].weight = np.stack((w1_idxs, w2_idxs), axis=1)
                else:
                    wb_random_idxs[l_name].weight = w1_idxs
            if n_wb_removed.bias > 0:
                bias_shape = wb_shapes[l_name].bias
                wb_random_idxs[l_name].bias = np.random.randint(
                    0, bias_shape, (n_wb_removed.bias,)
                )

        cur_rand_idx_dict = {l_name: WBInfo(0, 0) for l_name in la_layer_names}
        for i, wi in enumerate(iinfo.weights_removed):
            layer = model_wrapper.get_layer_by_name(wi.layer_name)
            full_weight_shape = layer.weight.shape
            new_wi = copy.deepcopy(wi)

            idx = util.convert_to_serializable(wi.idx)
            if hasattr(idx, "__len__"):
                if len(wi.idx) == 2:
                    cur_idx_idx = cur_rand_idx_dict[wi.layer_name].weight
                    rand_idx1, rand_idx2 = wi.idx
                    if randomize_first_dim:
                        rand_idx1 = wb_random_idxs[wi.layer_name].weight[cur_idx_idx][0]
                    if randomize_second_dim:
                        rand_idx2 = wb_random_idxs[wi.layer_name].weight[cur_idx_idx][1]
                    new_wi.idx = (rand_idx1, rand_idx2)
                    new_wi.weight_value = layer.weight[rand_idx1, rand_idx2]
                    cur_rand_idx_dict[wi.layer_name].weight += 1
                elif len(wi.idx) == 1:
                    rand_idx1 = wi.idx
                    cur_idx_idx = getattr(cur_rand_idx_dict[wi.layer_name], wi.type)
                    if randomize_first_dim or randomize_second_dim:
                        rand_idx1 = getattr(wb_random_idxs[wi.layer_name], wi.type)[
                            cur_idx_idx
                        ]
                    new_wi.idx = rand_idx1

                    setattr(new_wi, wi.type, rand_idx1)
                    setattr(cur_rand_idx_dict[wi.layer_name], wi.type, cur_idx_idx + 1)
                    new_wi.weight_value = getattr(layer, wi.type)[rand_idx1]
            else:
                if randomize_first_dim or randomize_second_dim:
                    cur_idx_idx = getattr(cur_rand_idx_dict[wi.layer_name], wi.type)
                    rand_idx1 = getattr(wb_random_idxs[wi.layer_name], wi.type)[
                        cur_idx_idx
                    ]
                    new_wi.idx = rand_idx1
                    log.info(
                        f"layer name: {wi.layer_name}, type: {wi.type}, shape: {getattr(layer, wi.type).shape}, rand_idx1: {rand_idx1}"
                    )
                    new_wi.weight_value = getattr(layer, wi.type)[rand_idx1]
                    setattr(cur_rand_idx_dict[wi.layer_name], wi.type, cur_idx_idx + 1)

            iinfo.weights_removed[i] = new_wi

        transform_weights_fn(model_wrapper, iinfo.weights_removed)

        perplexity = None
        if eval_fn is not None:
            perplexity = eval_fn(model_wrapper._model_original)
            print("perplexity: ", perplexity)

        cumulative_time_taken += time.time() - start_time
        random_inference_infos.append(
            InferenceInfo(
                iteration=iinfo.iteration,
                input_tokens=iinfo.input_tokens,
                perplexity=perplexity,
                cumulative_time_taken=cumulative_time_taken,
                weights_removed=iinfo.weights_removed,
                activation_info=None,
            )
        )
    return random_inference_infos


def get_activation_dynamics_topk_weights(
    model,
    model_inputs,
    k_activations_per_iteration=1,
    k_weights_per_iteration=1,
    transform_weights_fn=remove_weights_from_model,
    eval_fn=None,
    n_iterations=100,
    la_layers_config: LALayersConfig | None = None,
):
    def get_activations_fn(model, model_inputs):
        return get_topk_activations(
            model, model_inputs, k_activations_per_iteration, la_layers_config
        )

    def get_influential_weights_fn(large_activations):
        return get_topk_influential_weights(large_activations, k_weights_per_iteration)

    return compute_maxactivation_dynamics(
        model=model,
        model_inputs=model_inputs,
        get_activation_info_fn=get_activations_fn,
        get_weights_fn=get_influential_weights_fn,
        eval_fn=eval_fn,
        n_iterations=n_iterations,
        transform_weights_fn=transform_weights_fn,
    )


def get_activation_dynamics_topkglobal_weights(
    model,
    model_inputs,
    k_activations_per_iteration=50,
    k_weights_per_iteration=1,
    transform_weights_fn=remove_weights_from_model,
    eval_fn=None,
    n_iterations=100,
    la_layers_config: LALayersConfig | None = None,
):
    def get_activations_fn(model, model_inputs):
        return get_topk_activations(
            model, model_inputs, k_activations_per_iteration, la_layers_config
        )

    def get_influential_weights_fn(large_activations):
        return get_topk_influential_weights_global(
            large_activations, k_weights_per_iteration
        )

    return compute_maxactivation_dynamics(
        model=model,
        model_inputs=model_inputs,
        get_activation_info_fn=get_activations_fn,
        get_weights_fn=get_influential_weights_fn,
        transform_weights_fn=transform_weights_fn,
        eval_fn=eval_fn,
        n_iterations=n_iterations,
    )


def get_activation_dynamics_zeroing_topkactivations_weights(
    model,
    model_inputs,
    k_activations_per_iteration=1,
    transform_weights_fn=remove_weights_from_model,
    eval_fn=None,
    n_iterations=100,
    la_layers_config: LALayersConfig | None = None,
):
    def get_activations_fn(model, model_inputs):
        return get_topk_activations(
            model, model_inputs, k_activations_per_iteration, la_layers_config
        )

    def get_influential_weights_fn(large_activations):
        return get_zeroing_weights_global(large_activations)

    return compute_maxactivation_dynamics(
        model=model,
        model_inputs=model_inputs,
        get_activation_info_fn=get_activations_fn,
        get_weights_fn=get_influential_weights_fn,
        transform_weights_fn=transform_weights_fn,
        eval_fn=eval_fn,
        n_iterations=n_iterations,
    )


def get_activation_dynamics_massive_weights(
    model,
    model_inputs,
    k_activations_per_iteration=1,
    transform_weights_fn=remove_weights_from_model,
    eval_fn=None,
    n_iterations=100,
    la_layers_config: LALayersConfig | None = None,
):
    def get_activations_fn(model, model_inputs):
        return get_topk_activations(
            model, model_inputs, k_activations_per_iteration, la_layers_config
        )

    def get_massive_weights_fn(large_activations):
        return get_topk_massive_weights(large_activations, k_activations_per_iteration)

    return compute_maxactivation_dynamics(
        model=model,
        model_inputs=model_inputs,
        get_activation_info_fn=get_activations_fn,
        get_weights_fn=get_massive_weights_fn,
        eval_fn=eval_fn,
        n_iterations=n_iterations,
        transform_weights_fn=transform_weights_fn,
    )


def get_activation_dynamics_maxinput_weights(
    model,
    model_inputs,
    k_activations_per_iteration=1,
    k_weights_per_iteration=1,
    transform_weights_fn=remove_weights_from_model,
    eval_fn=None,
    n_iterations=100,
    la_layers_config: LALayersConfig | None = None,
):
    def get_activations_fn(model, model_inputs):
        return get_topk_activations(
            model, model_inputs, k_activations_per_iteration, la_layers_config
        )

    def get_maxinput_weights_fn(large_activations):
        return get_topk_maxinput_weights(large_activations, k_weights_per_iteration)

    return compute_maxactivation_dynamics(
        model=model,
        model_inputs=model_inputs,
        get_activation_info_fn=get_activations_fn,
        get_weights_fn=get_maxinput_weights_fn,
        eval_fn=eval_fn,
        n_iterations=n_iterations,
        transform_weights_fn=transform_weights_fn,
    )


def get_activation_dynamics_maxinputglobal_weights(
    model,
    model_inputs,
    k_activations_per_iteration=1,
    k_weights_per_iteration=1,
    transform_weights_fn=remove_weights_from_model,
    eval_fn=None,
    n_iterations=100,
    la_layers_config: LALayersConfig | None = None,
):
    def get_activations_fn(model, model_inputs):
        return get_topk_activations(
            model, model_inputs, k_activations_per_iteration, la_layers_config
        )

    def get_maxinput_weights_fn(large_activations):
        return get_topk_maxinput_weights_global(
            large_activations, k_weights_per_iteration
        )

    return compute_maxactivation_dynamics(
        model=model,
        model_inputs=model_inputs,
        get_activation_info_fn=get_activations_fn,
        get_weights_fn=get_maxinput_weights_fn,
        eval_fn=eval_fn,
        n_iterations=n_iterations,
        transform_weights_fn=transform_weights_fn,
    )


def get_topk_maxinput_weights(
    large_activations: list[SingleLargeActivationInfo], n_topk_weights: int
):
    topk_weights = []
    for i, la in enumerate(large_activations):
        if i >= n_topk_weights:
            break

        # for each large activation, we go over weight row/column and find
        # the first non-zero weight because we might already removed weight
        # with the maximum input
        idx_j = int(la.idx[-1])
        idx_k_arr = torch.argsort(torch.abs(la.inputs), descending=True)
        for idx_k in idx_k_arr:
            idx = la.get_full_weight_index(idx_k)
            weight_val = la.weights[idx_k]
            if weight_val != 0:
                break

        topk_weights.append(
            WeightInfo(
                layer_name=la.layer_name,
                idx=idx,
                activation_value=float(la.value),
                weight_value=la.weights[idx_k].detach().cpu(),
            )
        )
    return topk_weights


def get_topk_maxinput_weights_global(
    large_activations: list[SingleLargeActivationInfo], n_topk_weights: int
):
    topk_weights = []

    topk_inputs = []
    # some weights might be zero, so we need to take more inputs to be sure
    n_topk_inputs_to_take = max(2 * n_topk_weights, 20)
    for la_idx, la in enumerate(large_activations):
        la_topk_inputs = torch.argsort(torch.abs(la.inputs), descending=True)[
            :n_topk_inputs_to_take
        ]
        for inp_idx, val in enumerate(la_topk_inputs):
            topk_inputs.append((la_idx, inp_idx, val))

    topk_inputs.sort(key=lambda x: abs(x[2]), reverse=True)
    print("n topk inputs: ", len(topk_inputs))
    n_weights_added = 0
    for la_idx, inp_idx, val in topk_inputs:
        if n_weights_added >= n_topk_weights:
            break

        la = large_activations[la_idx]
        idx_k = int(inp_idx)
        idx = la.get_full_weight_index(idx_k)
        weight_val = la.weights[idx_k].detach().cpu()
        if weight_val == 0:
            continue
        topk_weights.append(
            WeightInfo(
                layer_name=la.layer_name,
                idx=idx,
                activation_value=val,
                weight_value=weight_val,
            )
        )
        n_weights_added += 1
    print("topk_weights: ", topk_weights)
    return topk_weights


def get_zeroing_weights_global(large_activations: list[SingleLargeActivationInfo]):
    all_influential_weights = []
    for la in large_activations:
        all_influential_weights.extend(la.get_weights_by_influence())
    all_influential_weights.sort(key=lambda x: x.influence, reverse=True)
    return all_influential_weights


def get_topk_influential_weights_global(
    large_activations: list[SingleLargeActivationInfo], n_topk_weights: int
):
    all_influential_weights = []
    for la in large_activations:
        all_influential_weights.extend(la.get_weights_by_influence())
    all_influential_weights.sort(key=lambda x: x.influence, reverse=True)
    return all_influential_weights[:n_topk_weights]


def get_topk_influential_weights(
    large_activations: list[SingleLargeActivationInfo], n_topk_weights: int
):
    topk_influential_weights = []
    # print("large_activations: ", large_activations)
    for la in large_activations:
        influential_weights = la.get_weights_by_influence()

        for weight_info in influential_weights:
            topk_influential_weights.append(weight_info)
            if len(topk_influential_weights) >= n_topk_weights:
                break
        if len(topk_influential_weights) >= n_topk_weights:
            break

    # print("topk_influential_weights: ", topk_influential_weights)

    topk_influential_weights.sort(key=lambda x: x.influence, reverse=True)
    return topk_influential_weights


# massive weights is the whole weight row,
# so we need to return W.shape[1] * n_topk_weights weights
def get_topk_massive_weights(large_activations, n_topk_activations):
    res = []
    for la in large_activations[:n_topk_activations]:
        weights = []
        print(f"la.weights.shape: {la.weights.shape}")
        for idx_k in range(int(la.weights.shape[0])):
            idx_j = la.idx[-1]
            idx = (idx_k, idx_j)
            if la.weights_transposed:
                idx = (idx_j, idx_k)
            w = WeightInfo(
                layer_name=la.layer_name,
                idx=idx,
                activation_value=float(la.value),
                weight_value=la.weights[idx_k].detach().cpu(),
            )
            weights.append(w)
        res.extend(weights)
    return res


def get_array_info(nparr, functions=[np.min, np.mean, np.median, np.max]):
    res = ""
    for func in functions:
        res += f"{func.__name__}: {func(nparr)}, "
    sorted_nparr = np.sort(nparr.flatten())
    res += f"n_elements: {nparr.size} "
    res += f"99 percentile: {np.percentile(nparr, 99)} "
    res += f"top 20: {sorted_nparr[-20:]} "
    res += f"top 50th: {sorted_nparr[-50]} "
    res += f"top 100th: {sorted_nparr[-100]} "
    res += f"top 500th: {sorted_nparr[-500]} "
    res += f"top 1000th: {sorted_nparr[-1000]} "
    res += f"top 2000th: {sorted_nparr[-2000]} "
    return res


def filter_repeating_activations(activation_arr: list[SingleLargeActivationInfo]):
    added_idxs = set()
    log.info(f"==================== filtering repeating activations")
    res = []
    for la in activation_arr:
        idx_no_batch_no_token = int(la.idx[-1])
        activation_descr = (la.layer_name, idx_no_batch_no_token)
        if activation_descr in added_idxs:
            # log.info(f"skipping repeating activation: {activation_descr}")
            continue
        added_idxs.add(activation_descr)
        res.append(la)
    return res


def argmax_multidim(arr):
    if isinstance(arr, torch.Tensor):
        argmax_flattened = torch.argmax(arr.abs().flatten())
        return tuple(map(int, torch.torch.unravel_index(argmax_flattened, arr.shape)))
    elif isinstance(arr, np.ndarray):
        argmax_flattened = np.argmax(arr.abs().flatten())
        return tuple(map(int, np.unravel_index(argmax_flattened, arr.shape)))
    else:
        raise ValueError(f"Unsupported type: {type(arr)}")


def get_topk_activations(
    model, model_inputs, n_topk, la_layers_config: LALayersConfig | None = None
):
    log.info(f"=============== n_topk: {n_topk}")

    def get_activations_idxs_fn(activations):
        # argsort works for any K but it's complexity is O(n log n)
        if len(activations.shape) == 3:
            n_tokens = activations.shape[1]
        else:
            n_tokens = 1
        out_abs = activations.flatten().abs()
        # out_abs = activations.flatten()

        # out_abs = activations.abs()
        # log.info(f"n_topk: {n_topk}; n_tokens: {n_tokens}")
        k_to_get = n_topk * n_tokens
        k_to_get = min(k_to_get, out_abs.shape[0])
        out_top_K = torch.topk(out_abs.flatten(), k=k_to_get)
        out_top_K_idxs = out_top_K.indices
        log.debug(f"out_top_K_idxs: {out_top_K_idxs}")
        return out_top_K_idxs

    activations_info = get_activations_info(
        model, model_inputs, get_activations_idxs_fn, la_layers_config
    )
    size_before_filtering = len(activations_info.large_activations)
    activations_info.large_activations = filter_repeating_activations(
        activations_info.large_activations
    )
    size_after_filtering = len(activations_info.large_activations)
    log.info(
        f"size_before_filtering: {size_before_filtering}, size_after_filtering: {size_after_filtering}"
    )

    # log.info(f"large activations sorted?: {sorted(activations_info.large_activations, key=lambda x: x.value, reverse=True)}")
    activations_info.large_activations = sorted(
        activations_info.large_activations, key=lambda x: abs(x.value), reverse=True
    )
    activations_info.large_activations = activations_info.large_activations[:n_topk]
    log.debug(
        f"activations_info.large_activations: {activations_info.large_activations}"
    )
    return activations_info


def get_activations_over_threshold(model, model_inputs, threshold=2.0):
    def get_activations_idxs_fn(activations):
        # print("activations: ", activations)
        out_abs = activations.abs()
        out_i = torch.nonzero(out_abs.flatten() > threshold).flatten()
        # print(f"====out_i: {out_i}")
        return out_i

    activations_info = get_activations_info(
        model, model_inputs, get_activations_idxs_fn
    )

    return activations_info


@dataclass
class ModelTensor:
    # we store data of the particular tensor (say, ATTN_K)
    # even if it's a part of the larger tensor in the model
    # (e.g., ATTN_K is a part of attn_qkv tensor)
    # This data is like a pointer: when we modify it, we modify the
    # original model tensor
    #
    # We store idx offset to get the index in the original model
    # tensor (so we can find and modify element by index without using
    # this class)
    data: torch.Tensor
    idx_offset: int


@dataclass
class LALayerData:
    # name of the layer (e.g., "0.mlp.down.0")
    layer_name: str

    # "weight"/"bias"/"activation" -> ModelTensor
    tensors: dict[str, ModelTensor]

    is_w_transposed: bool = False


@dataclass
class ModelBlockLAData:
    layers: dict[LALayerType, LALayerData]


# @dataclass
# class MaxActivationInfo:
#     max_activation_dict_arr: list[dict[str, float]]

#     def max_groupped_by_block(self):
#         n_blocks = len(self.max_activation_dict_arr)
#         res = [None for _ in range(n_blocks)]
#         for block_idx, max_activation_dict in enumerate(self.max_activation_dict_arr):
#             cur_block_max = 0
#             for name, cur_max in max_activation_dict.items():
#                 if cur_max > cur_block_max:
#                     cur_block_max = cur_max
#                     res[block_idx] = cur_max
#         return res

#     def max_groupped_by_layer(self):
#         n_blocks = len(self.max_activation_dict_arr)
#         if n_blocks == 0:
#             return None
#         layer_types = set(self.max_activation_dict_arr[0].keys())
#         res = {l_type: 0 for l_type in layer_types}

#         for block_idx, max_activation_dict in enumerate(self.max_activation_dict_arr):
#             for l_name, cur_max in max_activation_dict.items():
#                 if cur_max > res[l_name]:
#                     res[l_name] = cur_max
#         return res


class MaxActivationInfo:
    def __init__(self, max_activation_dict_arr: list[dict[str, float]]):
        df_dict = []
        for block_idx, max_activation_dict in enumerate(max_activation_dict_arr):
            for l_name, l_max in max_activation_dict.items():
                df_dict.append(
                    {
                        "block_idx": block_idx,
                        "layer_name": l_name,
                        "max_activation": l_max,
                    }
                )
        self.df = pd.DataFrame(df_dict)


def get_maxtoken_data(activations, inputs=None):
    activations_argmax = argmax_multidim(activations)
    # log.info(f"{name} activations_argmax: {activations_argmax}")
    # log.info(f"inputs shape: {inputs.shape}")
    # log.info(f"activations shape: {activations.shape}")
    if len(activations.shape) == 3:
        # mlp layer (MLP_UP, MLP_DOWN, MLP_GATE)
        token_argmax = activations_argmax[1]
        activations = activations[:, token_argmax, :]
        if inputs is not None:
            inputs = inputs[:, token_argmax, :]
    elif len(activations.shape) == 2:
        # attention layer (ATTN_K, ATTN_Q, ATTN_V)
        token_argmax = activations_argmax[0]
        activations = activations[token_argmax, :]
        if inputs is not None:
            inputs = inputs[token_argmax, :]
    else:
        # attention layernorm (ATTN_K_NORM/ATTN_Q_NORM)
        pass

    if inputs is not None:
        return activations, inputs
    else:
        return activations


# @dataclass
class ModelActivationData:
    blocks: list[ModelBlockLAData]

    # layers directly used to compute large activations
    la_layers_config: LALayersConfig | None = None
    # all hooked layers?
    # hooked_layers: BlockSelection | None = None

    def __init__(self, la_hook_info_arr: list[dict], la_layers_config: LALayersConfig):
        self.la_hook_info_arr = la_hook_info_arr
        self.la_layers_config = la_layers_config
        model_blocks_data = []
        hooked_layers = set()

        for block_idx, la_hook_info in enumerate(la_hook_info_arr):
            for name, layer_activations in la_hook_info["activations"].items():
                # It's not straightforward: we store all hooked layers in this structure.
                # When the layer is defined in the reverse_layer_map, we use LaLayerType as a key
                # When it's defined in the model, we use its name from the model.
                # It's a mess in terms of types, but, in this way, we can store all layers of the
                # model (not just where we compute LargeActivations and remove weights from)
                # and compute stats for them. It might be helpful: for example, we may
                # forget or don't know about some layer in the reverse_layer_map, but we still
                # will see that it has the largest activation in the model if it has it.

                if name in la_hook_info["sublayers"]:
                    sublayer_arr = la_hook_info["sublayers"][name]
                else:
                    sublayer_arr = [name]

                n_sublayers = len(sublayer_arr)
                activation_val_arr = layer_activations.chunk(n_sublayers, dim=-1)
                activation_shape = activation_val_arr[0].shape
                activation_offset_arr = create_offsets(
                    layer_activations.shape, n_sublayers, -1
                )

                is_w_transposed = la_hook_info["w_transposed"][name]
                w_split_dim = 0 if is_w_transposed else 1
                full_weights = la_hook_info["weights"][name]
                w_val_arr = full_weights.chunk(n_sublayers, dim=w_split_dim)
                w_offset_arr = create_offsets(
                    full_weights.shape, n_sublayers, w_split_dim
                )

                # inputs_val_arr = la_hook_info["inputs"][name].chunk(n_sublayers, dim=-1)
                # inputs_offset_arr = create_offsets(layer_activations.shape, n_sublayers, -1)
                inputs_val_arr = [
                    la_hook_info["inputs"][name] for _ in range(n_sublayers)
                ]
                inputs_offset_arr = [0 for _ in range(n_sublayers)]

                if la_hook_info["biases"][name] is not None:
                    full_biases = la_hook_info["biases"][name]
                    bias_val_arr = full_biases.chunk(n_sublayers, dim=-1)
                    bias_offset_arr = create_offsets(full_biases.shape, n_sublayers, -1)
                    # bias_offset_arr = [i * bias_shape[0] for i in range(n_sublayers)]
                else:
                    bias_val_arr = [None] * n_sublayers
                    bias_offset_arr = [None] * n_sublayers

                block_layers = {}
                for i, sublayer in enumerate(sublayer_arr):
                    activations_val = activation_val_arr[i]
                    weights_val = w_val_arr[i]
                    bias_val = bias_val_arr[i]
                    inputs_val = inputs_val_arr[i]

                    weights_offset = w_offset_arr[i]
                    activation_offset = activation_offset_arr[i]
                    bias_offset = bias_offset_arr[i]
                    inputs_offset = inputs_offset_arr[i]

                    block_layers[sublayer] = LALayerData(
                        layer_name=f"{block_idx}.{name}",
                        tensors={
                            "activations": ModelTensor(
                                data=activations_val, idx_offset=activation_offset
                            ),
                            "weights": ModelTensor(
                                data=weights_val, idx_offset=weights_offset
                            ),
                            "biases": ModelTensor(
                                data=bias_val, idx_offset=bias_offset
                            ),
                            "inputs": ModelTensor(
                                data=inputs_val, idx_offset=inputs_offset
                            ),
                        },
                        is_w_transposed=is_w_transposed,
                    )
                    hooked_layers.add(sublayer)
                model_blocks_data.append(ModelBlockLAData(layers=block_layers))

        self.blocks = model_blocks_data
        self.hooked_layers = list(hooked_layers)
        log.info(f"======================== hooked_layers: {self.hooked_layers}")

    def get_grouped_activations(
        self, layer_type: LALayerType | None = None, maxtoken_only: bool = False
    ):
        layers_to_group = set()
        # return all layers we hooked by default
        if layer_type is None:
            layers_to_group = self.hooked_layers
            log.info(f"======================== hooked_layers: {layers_to_group}")
        else:
            # or only specific layers when layer_type is specified (e.g., ATTN_K | ATTN_Q)
            for l_type in LALayerType:
                if l_type in layer_type:
                    layers_to_group.add(l_type)

        res = {l_type: [] for l_type in layers_to_group}
        for block in self.blocks:
            for layer_type, layer_data in block.layers.items():
                if layer_type not in layers_to_group:
                    log.info(
                        f"skipping {layer_type} since it's not in {layers_to_group}"
                    )
                    continue

                activations = layer_data.tensors["activations"].data
                if maxtoken_only:
                    activations = get_maxtoken_data(activations)
                res[layer_type].append(activations)
        return res

    # TODO: get argmax of abs, and then get value (not its abs)
    def get_max_activations_by_block(self):
        grouped_activations = self.get_grouped_activations()
        block_max_arr = [0 for _ in range(len(self.blocks))]
        for layer_type, activations_arr in grouped_activations.items():
            for block_idx, activations in enumerate(activations_arr):
                cur_max = activations.abs().max()
                if cur_max > block_max_arr[block_idx]:
                    block_max_arr[block_idx] = cur_max
        return block_max_arr

    def get_max_activations_by_layer(self):
        grouped_activations = self.get_grouped_activations()
        layer_max_dict = defaultdict(int)
        for layer_type, activations_arr in grouped_activations.items():
            for block_idx, activations in enumerate(activations_arr):
                cur_max = activations.abs().max()
                if cur_max > layer_max_dict[layer_type]:
                    layer_max_dict[layer_type] = cur_max
        return layer_max_dict

    def __str__(self):
        blocks_str = "\n"
        for block in self.blocks:
            for layer_type, layer_data in block.layers.items():
                blocks_str += (
                    f"layer type: {layer_type}, layer_name: {layer_data.layer_name}\n"
                )
                blocks_str += f"activations: {layer_data.tensors['activations'].data.shape}, {layer_data.tensors['activations'].idx_offset}\n"
                blocks_str += f"weights:     {layer_data.tensors['weights'].data.shape}, {layer_data.tensors['weights'].idx_offset}, {layer_data.is_w_transposed}\n"
                blocks_str += f"inputs:      {layer_data.tensors['inputs'].data.shape}, {layer_data.tensors['inputs'].idx_offset}\n"
                if layer_data.tensors["biases"].data is not None:
                    blocks_str += f"biases:      {layer_data.tensors['biases'].data.shape}, {layer_data.tensors['biases'].idx_offset}\n"
                blocks_str += "\n"
        return f"ModelActivationData(blocks={blocks_str}, la_layers_config={self.la_layers_config})"

    def __repr__(self):
        return self.__str__()

    # TODO: LALayerType.MLP_UP_PROJ_AND_GATE_SAME_ACTIVATION
    def get_large_activations(
        self, get_activations_idxs_fn, process_maxtoken_only=True
    ):
        large_activations = []
        blocks_to_hook = self.la_layers_config.get_blocks_to_hook(len(self.blocks))
        for block_idx, block_data in enumerate(self.blocks):
            if block_idx not in blocks_to_hook:
                continue
            for layer_type, layer_data in block_data.layers.items():
                if isinstance(layer_type, str):
                    log.info(
                        f"skipping {layer_type} since it's not in {self.la_layers_config.layer_type}"
                    )
                    continue
                if layer_type not in self.la_layers_config.layer_type:
                    continue
                activations = layer_data.tensors["activations"].data
                inputs = layer_data.tensors["inputs"].data
                if process_maxtoken_only:
                    activations, inputs = get_maxtoken_data(activations, inputs)

                la_idxs_onedim = get_activations_idxs_fn(activations.contiguous())
                la_idxs = torch.stack(
                    torch.unravel_index(la_idxs_onedim, activations.shape), dim=1
                )

                weights = layer_data.tensors["weights"].data
                biases = layer_data.tensors["biases"].data

                layer_name = layer_data.layer_name

                log.debug(
                    f"processing layer {layer_type} {layer_name}; n_la_idxs: {len(la_idxs)}"
                )

                activation_offset = layer_data.tensors["activations"].idx_offset

                weights_transposed = layer_data.is_w_transposed

                # here is how we get the indexes:
                # massive_activation_ij = np.sum(input_row_i * weight_row_j)
                # input_row_idx = out_max_idxs[1] # index of input row that is used in computation of the ouput value
                # weight_row_idx = out_max_idxs[2] # it's column in matmul but we multiply by W.T, so it's row in the original weights
                # to find superweights, we need to find k=argmax(abs(input_row_i))
                # then, weights[j,k] is a superweight, and weights[j,:] is a massive weights row

                for idx in la_idxs:
                    idx = idx.detach().cpu()
                    one_dimensional_weight = False
                    if len(weights.shape) == 2:
                        if weights_transposed:
                            la_weights = weights[idx[-1], :].detach().cpu()
                        else:
                            la_weights = weights[:, idx[-1]].detach().cpu()
                    elif len(weights.shape) == 1:
                        one_dimensional_weight = True
                        la_weights = weights.detach().cpu()
                    else:
                        raise ValueError(f"weights shape: {weights.shape}")

                    la_inputs = inputs[tuple(idx[:-1])].detach().cpu()
                    assert (
                        la_inputs.flatten().shape[0] == la_weights.flatten().shape[0]
                    ), (
                        f"la_inputs.flatten().shape: {la_inputs.flatten().shape}; la_weights.flatten().shape: {la_weights.flatten().shape}"
                    )
                    la_value = activations[tuple(idx)].detach().cpu()

                    la_bias = None
                    if biases is not None:
                        la_bias = biases[idx[-1]].detach().cpu()

                    la = SingleLargeActivationInfo(
                        layer_name=layer_name,
                        idx=idx,
                        weights=la_weights,
                        bias=la_bias,
                        inputs=la_inputs,
                        value=la_value,
                        weights_transposed=weights_transposed,
                        offset=activation_offset[-1],
                        one_dimensional_weight=one_dimensional_weight,
                    )
                    if np.any(np.array(la_weights) == 0):
                        log.debug(
                            f"========================= some weights are zero on activation: {la}"
                        )
                    large_activations.append(la)

        return large_activations


def create_offsets(activation_shape, n_sublayers, dim=-1):
    if dim < 0:
        dim = len(activation_shape) + dim
    offset_template = [0] * len(activation_shape)
    stride = activation_shape[dim] // n_sublayers
    result = []
    for i in range(n_sublayers):
        offset = offset_template.copy()
        offset[dim] = i * stride
        result.append(tuple(offset))
    return result


def get_activations_info(
    model_wrapper: ModelWrapper,
    model_inputs,
    get_activations_idxs_fn,
    la_layers_config: LALayersConfig | None = None,
    process_maxtoken_only: bool = True,
):
    # Register hooks on MLP (feed-forward) output layers
    # maxabs_all_layers_activations_arr = [{} for _ in range(len(model_wrapper.blocks))]

    # # TODO?: add block_idx to have maxabs_all_layers_activations[block_idx][name]
    # def get_maxabs_all_layers_hook(block_idx, name):
    #     def hook_fn(module, input, output):
    #         activations = output
    #         maxabs_all_layers_activations_arr[block_idx][name] = activations.abs().max().detach().cpu()

    #     return hook_fn

    # for some reason, the array of such dicts is not working: probably, we somehow modify
    # model weights just by registering hooks
    la_hook_dict_arr = [
        {
            "activations": {},
            "weights": {},
            "inputs": {},
            "biases": {},
            "w_transposed": {},
            "sublayers": {},
        }
        for _ in range(len(model_wrapper.blocks))
    ]

    def get_large_activations_hook(block_idx, name):
        def hook_fn(module, input, output):
            # parts = name.split(".")
            # block_idx = int(parts[0])
            # layer_name = parts[1]
            # Get device for materialization if needed
            device = next(module.parameters()).device
            # log.info(f"Module device: {device}")
            # Get tensors and move to CPU
            activations = output
            inputs = input[0]

            # log.info(f"block_idx: {block_idx}; name: {name};  attrs: {module.__dict__}")

            la_hook_dict_arr[block_idx]["activations"][name] = activations
            la_hook_dict_arr[block_idx]["inputs"][name] = inputs
            la_hook_dict_arr[block_idx]["w_transposed"][name] = (
                "conv1d" not in str(type(module)).lower()
            )

            if name in model_wrapper.reverse_layer_map:
                la_hook_dict_arr[block_idx]["sublayers"][name] = (
                    model_wrapper.reverse_layer_map[name]
                )

            if hasattr(module, "weight"):
                # log.info(f"{block_idx}.{name} has weight")
                weights = module.weight
                la_hook_dict_arr[block_idx]["weights"][name] = weights
                log.debug(
                    f"{name} w shape: {weights.shape}; weights dtype: {weights.dtype}"
                )
                biases = None
                if hasattr(module, "bias"):
                    biases = module.bias
                la_hook_dict_arr[block_idx]["biases"][name] = biases

                log.debug(
                    f"{name} biases shape: {biases.shape if biases is not None else None}"
                )
            # np.save(f"{DUMP_DIR}/activations_{name}.npy", activations.cpu().numpy())
            # np.save(f"{DUMP_DIR}/weights_{name}.npy", weights.cpu().numpy())
            # np.save(f"{DUMP_DIR}/inputs_{name}.npy", inputs.cpu().numpy())
            log.debug(f"{name} inp shape: {inputs.shape}; inputs dtype: {inputs.dtype}")
            log.debug(
                f"{name} out shape: {activations.shape}; output dtype: {activations.dtype}"
            )

        return hook_fn

    hooks = []

    if la_layers_config is None:
        la_layers_config = LALayersConfig(layer_type=LALayerType.MLP_UP_PROJ)
    blocks_to_hook = la_layers_config.get_blocks_to_hook(len(model_wrapper.blocks))

    # register hooks
    for block_idx, block in enumerate(model_wrapper.blocks):
        # layer_name = f"block_{i}"
        # layer_name = f"{block_idx}"

        for sublayer_name, sublayer in block.named_modules():
            # I'm not sure if it's possible to also compute large activations
            # inside of the attention mechanism without writing a lot of code,
            # so we work only with linear layers
            # log.info(f"============== sublayer: {sublayer}")
            if (
                isinstance(sublayer, nn.Linear)
                or isinstance(sublayer, pytorch_utils.Conv1D)
                or isinstance(sublayer, NORM_CLASSES)
            ):
                # current layer name is "{block_idx}"
                # log.info(f"================ adding hook to layer: {sublayer_name}")
                # full_layer_name = f"{block_idx}.{sublayer_name}"
                hooks.append(
                    sublayer.register_forward_hook(
                        get_large_activations_hook(block_idx, sublayer_name)
                    )
                )

        # if block_idx not in blocks_to_hook:
        #     continue

        # layer_to_hook_arr = la_layers_config.get_layers_to_hook(model_wrapper)
        # log.debug(f"layer_to_hook_arr (filtered): {layer_to_hook_arr}")

        # for layername_to_hook in layer_to_hook_arr:
        #     # hook_layer_name = layer_name
        #     # if layer_to_hook.layer:
        #     #     hook_layer_name = f"{layer_name}.{layer_to_hook.layer}"
        #     # layer = getattr(block, layer_to_hook.layer)
        #     layer = model_wrapper.get_layer_by_name(layername_to_hook, block)
        #     full_layer_name = f"{block_idx}.{layername_to_hook}"
        #     # if not layer_to_hook.sublayer:
        #     #     raise ValueError(f"sublayer is not set")

        #     # hook_layer_name = f"{hook_layer_name}.{layer_to_hook.sublayer}"
        #     # layer = getattr(layer, layer_to_hook.sublayer)
        #     if layer.weight.is_meta:
        #         log.info(f"META TENSOR DETECTED: {full_layer_name}")
        #     log.debug(f"layer: {layer}")
        #     hooks.append(
        #         layer.register_forward_hook(
        #             get_large_activations_hook(block_idx, layername_to_hook)
        #         )
        #     )
    log.info(f"inferencing with inputs: {model_inputs}")

    # if not os.path.exists(DUMP_DIR):
    #     os.makedirs(DUMP_DIR, exist_ok=True)

    with torch.no_grad():
        log.info(
            f"model_wrapper.model.device: {model_wrapper.model.device}; inputs device: {model_inputs['input_ids'].device}"
        )
        _ = model_wrapper._model_original(**model_inputs)

    log.info(f"la computed on: {la_layers_config.layer_type}")
    model_activation_data = ModelActivationData(
        la_hook_dict_arr, la_layers_config=la_layers_config
    )
    log.debug(f"model_activation_data: {model_activation_data}")

    large_activations = model_activation_data.get_large_activations(
        get_activations_idxs_fn
    )

    # Remove hooks
    for h in hooks:
        h.remove()

    large_activations_sorted = sorted(
        large_activations, key=lambda x: torch.abs(x.value), reverse=True
    )
    log.info(f"large_activations_sorted: {large_activations_sorted[:10]}")
    # maxabs_acts_arr = [(k,v) for k,v in maxabs_all_layers_activations.items()]
    # maxabs_acts_arr.sort(key=lambda x: abs(x[1]), reverse=True)
    # log.info(f"top 10 maxabs activations across ALL layers: {maxabs_acts_arr[:10]}")

    # log.info(
    #     f"max activation across ALL layers: {max_a_layer_name} = {max_a_all_layers}"
    # )
    activation_layers = model_activation_data.get_grouped_activations(
        maxtoken_only=SAVE_MAXTOKEN_DATA_ONLY
    )

    return ActivationInfo(
        large_activations=large_activations_sorted,
        activation_layers=activation_layers,
    )
