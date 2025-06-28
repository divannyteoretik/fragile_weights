import os
import numpy as np
import enum

import copy
import time
import torch
import torch.nn as nn
from dataclasses import dataclass

from transformers import AutoModelForCausalLM, AutoTokenizer

from util import log

DUMP_DIR = "INFERENCE_DUMP"

# INCLUDE_GATE_IN_UP_PROJ = True


# It would be nice to have an arbitrary function (as an argument to get_activations_info)
# that would get all activations and return a list of layer idxs or layer names to process
# It would require storing all activations, and it might be really expensive for large models
# So, for now, let's simplify the problem and set layers explicitly instead.


# TODO: use enum.Flag so we can combine multiple layer types
# and handle MLP_UP_PROJ_AND_GATE_SAME_ACTIVATION separately
class LALayerType(enum.Enum):
    MLP_DOWN_PROJ = enum.auto()

    MLP_UP_PROJ = enum.auto()

    # find the argmax(abs(up*gate)) activation, and remove the corresponding weights
    # from up and gate
    MLP_UP_PROJ_AND_GATE_SAME_ACTIVATION = enum.auto()

    # find argmax(abs(up)) and argmax(abs(gate)) and remove the
    # corresponding weights
    MLP_UP_PROJ_AND_GATE_INDEPENDENT = enum.auto()

    ATTN_OUT_PROJ = enum.auto()

    ATTN_V_PROJ = enum.auto()
    ATTN_K_PROJ = enum.auto()
    ATTN_Q_PROJ = enum.auto()

    ATTN_KQVO__MLP_UP_DOWN__INDEPENDENT = enum.auto()

    # find argmax(abs(norm(out))) and remove the corresponding weights
    # from out
    ATTN_OUT_PROJ_VIA_NORM = enum.auto()


# skip - don't work with that layer
# hook - work with that layer
class LALayerSelectionType(enum.Enum):
    SKIP = enum.auto()
    HOOK = enum.auto()


# idxs might be negative, in which case we take layers from the end of the model
# this class represent 'blocks' that we iterate over in the get_activations_info
# function.
@dataclass
class LALayerSelection:
    idxs: list[int]
    type: LALayerSelectionType | None = None


class ModelWrapper:
    # TODO: add v-proj to all models
    NET_LAYER_MAP = {
        "gpt2": {
            "mlp": "mlp",
            "mlp_up": "c_fc",
            "mlp_down": "c_proj",
            "attn": "attn",
            "attn_out_proj": "c_proj",
            "attn_norm": "ln_2",
        },
        "opt": {
            "mlp": "",
            "mlp_up": "fc1",
            "mlp_down": "fc2",
            "attn": "self_attn",
            "attn_out_proj": "out_proj",
            "attn_norm": "self_attn_layer_norm",
        },
        # smollm2, llama, mistral, gemma, qwen, olmo
        "llama": {
            "mlp": "mlp",
            "mlp_up": "up_proj",
            "mlp_down": "down_proj",
            "attn": "self_attn",
            "attn_out_proj": "o_proj",
            "attn_v_proj": "v_proj",
            "attn_k_proj": "k_proj",
            "attn_q_proj": "q_proj",
            "attn_norm": "post_attention_layernorm",
            "mlp_gate": "gate_proj",
        },
    }
    # TODO: read phi sources and figure out how to handle gate_up_proj
    NET_LAYER_MAP["phi"] = copy.deepcopy(NET_LAYER_MAP["llama"])
    del NET_LAYER_MAP["phi"]["mlp_gate"]
    NET_LAYER_MAP["phi"]["mlp_up"] = "gate_up_proj"

    def __init__(self, model):
        self._model_original = model
        self.model_type = None
        self.blocks = None
        self.init_model_info()

    def init_model_info(self):
        model = self._model_original
        log.info(f"Model type: {type(model)}")
        if hasattr(model, "module"):  # Handle DataParallel
            log.info("Found DataParallel, unwrapping via .module")
            model = model.module
        elif hasattr(model, "_original_module"):  # Handle device_map="auto"
            log.info("Found _original_module, unwrapping...")
            model = model._original_module

        if hasattr(model, "transformer"):  # GPT-2 style
            log.info("Detected GPT-2 style architecture?")
            self.blocks = model.transformer.h
            self.model_type = "gpt2"
        elif hasattr(model, "model") and hasattr(model.model, "layers"):  # Llama style
            log.info("Detected Llama style architecture")
            self.blocks = model.model.layers
            self.model_type = "llama"
        elif hasattr(model, "model") and hasattr(model.model, "decoder"):  # OPT style
            log.info("Detected OPT style architecture")
            self.blocks = model.model.decoder.layers
            self.model_type = "opt"
        else:
            log.info("Model structure:")
            if hasattr(model, "model"):
                log.info("- Has 'model' attribute")
                log.info(f"  - model type: {type(model.model)}")
                # log.info(f"  - model attributes: {dir(model.model)}")
            raise ValueError("Unsupported model architecture")

        self.model = model
        self.model_layer_attrs = self.get_model_layer_attrs()

    def get_model_layer_attrs(self):
        model_type = self.model_type
        res = {}
        res["mlp"] = self.NET_LAYER_MAP[model_type]["mlp"]
        res["mlp_up_proj"] = self.NET_LAYER_MAP[model_type]["mlp_up"]
        res["mlp_down_proj"] = self.NET_LAYER_MAP[model_type]["mlp_down"]
        res["attn"] = self.NET_LAYER_MAP[model_type]["attn"]
        res["attn_out_proj"] = self.NET_LAYER_MAP[model_type]["attn_out_proj"]
        res["attn_v_proj"] = self.NET_LAYER_MAP[model_type]["attn_v_proj"]
        res["attn_k_proj"] = self.NET_LAYER_MAP[model_type]["attn_k_proj"]
        res["attn_q_proj"] = self.NET_LAYER_MAP[model_type]["attn_q_proj"]
        if "mlp_gate" in self.NET_LAYER_MAP[model_type]:
            res["mlp_gate"] = self.NET_LAYER_MAP[model_type]["mlp_gate"]
        else:
            res["mlp_gate"] = None
        return res

    def get_layer_by_name(self, layer_name: str):
        layer = self.blocks
        attrs = layer_name.split(".")
        for attr in attrs:
            if attr.isdigit():
                layer = layer[int(attr)]
            else:
                layer = getattr(layer, attr)
        return layer


# TODO: use get_layer_by_name instead?
@dataclass
class LayerAccess:
    layer: str
    sublayer: str


@dataclass
class LALayersConfig:
    layer_type: LALayerType
    layer_selection: LALayerSelection

    # WARNING: this function modifies the layer_selection object in place
    def get_blocks_to_hook(self, n_blocks):
        n_blocks = n_blocks
        blocks_to_hook = set(range(n_blocks))
        blocks_to_skip = set()

        def maybe_convert_idx_to_positive(idx):
            if idx < 0:
                return idx + n_blocks
            return idx

        if self.layer_selection is None or self.layer_selection.idxs is None:
            self.layer_selection = LALayerSelection(
                idxs=list(range(n_blocks)), type=LALayerSelectionType.HOOK
            )
        idxs = self.layer_selection.idxs
        idxs = [*map(maybe_convert_idx_to_positive, idxs)]
        self.layer_selection.idxs = idxs
        if self.layer_selection.type == LALayerSelectionType.SKIP:
            blocks_to_skip = set(self.layer_selection.idxs)
        if self.layer_selection.type == LALayerSelectionType.HOOK:
            blocks_to_hook = set(self.layer_selection.idxs)

        blocks_to_hook = blocks_to_hook - blocks_to_skip
        return blocks_to_hook

    def get_layers_to_hook(self, model_wrapper: ModelWrapper):
        m_attrs = model_wrapper.model_layer_attrs
        layer_to_hook_arr = []
        match self.layer_type:
            case LALayerType.MLP_UP_PROJ:
                layer_to_hook_arr = [
                    LayerAccess(m_attrs["mlp"], m_attrs["mlp_up_proj"])
                ]
            case LALayerType.MLP_DOWN_PROJ:
                layer_to_hook_arr = [
                    LayerAccess(m_attrs["mlp"], m_attrs["mlp_down_proj"])
                ]
            case (
                LALayerType.MLP_UP_PROJ_AND_GATE_SAME_ACTIVATION
                | LALayerType.MLP_UP_PROJ_AND_GATE_INDEPENDENT
            ):
                layer_to_hook_arr = [
                    LayerAccess(m_attrs["mlp"], m_attrs["mlp_up_proj"]),
                    LayerAccess(m_attrs["mlp"], m_attrs["mlp_gate"]),
                ]
            case LALayerType.ATTN_OUT_PROJ:
                layer_to_hook_arr = [
                    LayerAccess(m_attrs["attn"], m_attrs["attn_out_proj"])
                ]
            case LALayerType.ATTN_V_PROJ:
                layer_to_hook_arr = [
                    LayerAccess(m_attrs["attn"], m_attrs["attn_v_proj"])
                ]
            case LALayerType.ATTN_K_PROJ:
                layer_to_hook_arr = [
                    LayerAccess(m_attrs["attn"], m_attrs["attn_k_proj"])
                ]
            case LALayerType.ATTN_Q_PROJ:
                layer_to_hook_arr = [
                    LayerAccess(m_attrs["attn"], m_attrs["attn_q_proj"])
                ]
            case LALayerType.ATTN_KQVO__MLP_UP_DOWN__INDEPENDENT:
                layer_to_hook_arr = [
                    LayerAccess(m_attrs["mlp"], m_attrs["mlp_up_proj"]),
                    LayerAccess(m_attrs["mlp"], m_attrs["mlp_down_proj"]),
                    LayerAccess(m_attrs["attn"], m_attrs["attn_v_proj"]),
                    LayerAccess(m_attrs["attn"], m_attrs["attn_k_proj"]),
                    LayerAccess(m_attrs["attn"], m_attrs["attn_q_proj"]),
                    LayerAccess(m_attrs["attn"], m_attrs["attn_out_proj"]),
                ]
            case _:  # TODO: handle ATTN_OUT_PROJ_VIA_NORM
                raise ValueError(f"Unsupported layer type: {self.layer_type}")
        return layer_to_hook_arr

    def get_layers_to_transform(self, model_wrapper: ModelWrapper):
        res = self.get_layers_to_hook(model_wrapper)
        # TODO: remove norm layer if we work with ATTN_OUT_PROJ_VIA_NORM
        return res


# examples:
# inputs = [-2000, -40, 20, 0]
# weights = [1,      1,  1, 1]
# result: {0: 2000, 1:20}
#
# inputs = [-2000, -20, 20, 0, 0, 0, 0, 0]
# weights = [1,      1,  1, 1, 0, 0, 0, 0]
# result: {0: 2000} # the rest weights balance each other out
def get_weights_influence(inputs, weights, rest_activation_threshold=0):
    assert inputs.shape == weights.shape, (
        f"inputs.shape: {inputs.shape}, weights.shape: {weights.shape}"
    )
    inputs = inputs.flatten()
    weights = weights.flatten()
    weights_influence = {}
    out_summands = inputs.flatten() * weights.flatten()
    out = torch.sum(out_summands)
    if out < 0:
        out_summands = -out_summands
    out_summands_idxs = torch.argsort(out_summands)
    out_summands_sorted = out_summands[out_summands_idxs]
    # print("out_summands_sorted: ", out_summands_sorted[-10:])

    cur_out_sum = 0
    for i, summand in enumerate(out_summands_sorted):
        if cur_out_sum + summand > 0:
            if cur_out_sum < 0:
                weights_influence[out_summands_idxs[i]] = cur_out_sum + summand
            else:
                weights_influence[out_summands_idxs[i]] = summand
        # TODO: make this algorithm more flexible: instead of acquiring influences until
        # we cut activation to almost zero, we can compute weights/influences necessary to
        # cut activation to some threshold
        # if cur_out_sum + summand - rest_activation_threshold > 0:
        #     if cur_out_sum - rest_activation_threshold < 0:
        #         influence = out_summands_sorted[i] + cur_out_sum - rest_activation_threshold
        #         should_break = True
        #     else:
        #         influence = out_summands_sorted[i]
        #     weights_influence[out_summands_idxs[i]] = influence
        #     if should_break:
        #         break
        cur_out_sum += summand
    weights_influence = dict(
        sorted(weights_influence.items(), key=lambda x: x[1], reverse=True)
    )

    weights_influence = {int(k): float(v) for k, v in weights_influence.items()}
    return weights_influence


@dataclass
class SingleLargeActivationInfo:
    layer_name: str
    idx: list[int]
    value: float
    weights: torch.Tensor | None = None
    inputs: torch.Tensor | None = None
    weights_transposed: bool = True  # false for gpt2
    full_weight_shape: tuple[int, int] | None = None

    def __str__(self):
        return f"LargeActivationInfo(layer_name={self.layer_name}, value={self.value}, idx={self.idx}, weights_transposed={self.weights_transposed})"

    def __repr__(self):
        return self.__str__()


@dataclass
class ActivationInfo:
    large_activations: list[SingleLargeActivationInfo]

    # max activations across ALL (linear) layers (even layers we don't remove weights from)
    maxabs_all_layers_activations: dict[str, float]

    # TODO: should it be a dict for different types of layers (up/down projection, etc.)?
    all_activations: dict[str, np.ndarray]


@dataclass
class WeightInfo:
    layer_name: str
    idx: tuple[int, int]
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
    perplexity: float
    cumulative_time_taken: float
    weights_removed: list[WeightInfo]
    activation_info: ActivationInfo
    iteration: int | None = None


def compute_maxactivation_dynamics(
    model,
    model_inputs,
    get_activation_info_fn,
    get_weights_fn,
    eval_fn,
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

        # if randomize_weights:
        #     for wi in new_weights_to_remove:
        #         rand_idx1 = torch.randint(0, wi.full_weight_shape[0], (1,))
        #         rand_idx2 = torch.randint(0, wi.full_weight_shape[1], (1,))
        #         wi.idx = (rand_idx1, rand_idx2)

        remove_weights_from_model(model_wrapper, new_weights_to_remove)

        perplexity = None
        if eval_fn is not None:
            perplexity = eval_fn(model_wrapper.model)
            print("perplexity: ", perplexity)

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


def compute_random_dynamics(
    model,
    model_inputs,
    inference_infos: list[InferenceInfo],
    eval_fn,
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

        for i, wi in enumerate(iinfo.weights_removed):
            layer = model_wrapper.get_layer_by_name(wi.layer_name)
            full_weight_shape = layer.weight.shape
            new_wi = copy.deepcopy(wi)
            rand_idx1, rand_idx2 = wi.idx
            if randomize_first_dim:
                rand_idx1 = torch.randint(0, full_weight_shape[0], (1,))
            if randomize_second_dim:
                rand_idx2 = torch.randint(0, full_weight_shape[1], (1,))
            new_wi.idx = (rand_idx1, rand_idx2)
            new_wi.weight_value = layer.weight[rand_idx1, rand_idx2]
            iinfo.weights_removed[i] = new_wi

        remove_weights_from_model(model_wrapper, iinfo.weights_removed)

        perplexity = None
        if eval_fn is not None:
            perplexity = eval_fn(model_wrapper.model)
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
    k_per_iteration=1,
    eval_fn=None,
    n_iterations=100,
    la_layers_config: LALayersConfig | None = None,
):
    def get_activations_fn(model, model_inputs):
        return get_topk_activations(
            model, model_inputs, k_per_iteration, la_layers_config
        )

    def get_influential_weights_fn(large_activations):
        return get_topk_influential_weights(large_activations, k_per_iteration)

    return compute_maxactivation_dynamics(
        model,
        model_inputs,
        get_activations_fn,
        get_influential_weights_fn,
        eval_fn,
        n_iterations,
    )


def get_activation_dynamics_topkglobal_weights(
    model,
    model_inputs,
    k_per_iteration=1,
    eval_fn=None,
    n_iterations=100,
    la_layers_config: LALayersConfig | None = None,
):
    def get_activations_fn(model, model_inputs):
        return get_topk_activations(
            model, model_inputs, k_per_iteration, la_layers_config
        )

    def get_influential_weights_fn(large_activations):
        return get_topk_influential_weights_global(large_activations, k_per_iteration)

    return compute_maxactivation_dynamics(
        model,
        model_inputs,
        get_activations_fn,
        get_influential_weights_fn,
        eval_fn,
        n_iterations,
    )


def get_activation_dynamics_zeroing_topkactivations_weights(
    model,
    model_inputs,
    k_per_iteration=1,
    eval_fn=None,
    n_iterations=100,
    la_layers_config: LALayersConfig | None = None,
):
    def get_activations_fn(model, model_inputs):
        return get_topk_activations(
            model, model_inputs, k_per_iteration, la_layers_config
        )

    def get_influential_weights_fn(large_activations):
        return get_zeroing_weights_global(large_activations)

    return compute_maxactivation_dynamics(
        model,
        model_inputs,
        get_activations_fn,
        get_influential_weights_fn,
        eval_fn,
        n_iterations,
    )


def get_activation_dynamics_massive_weights(
    model,
    model_inputs,
    k_per_iteration=1,
    eval_fn=None,
    n_iterations=100,
    la_layers_config: LALayersConfig | None = None,
):
    def get_activations_fn(model, model_inputs):
        return get_topk_activations(
            model, model_inputs, k_per_iteration, la_layers_config
        )

    def get_massive_weights_fn(large_activations):
        return get_topk_massive_weights(large_activations, k_per_iteration)

    return compute_maxactivation_dynamics(
        model,
        model_inputs,
        get_activations_fn,
        get_massive_weights_fn,
        eval_fn,
        n_iterations,
    )


def get_activation_dynamics_maxinput_weights(
    model,
    model_inputs,
    k_per_iteration=1,
    eval_fn=None,
    n_iterations=100,
    la_layers_config: LALayersConfig | None = None,
):
    def get_activations_fn(model, model_inputs):
        return get_topk_activations(
            model, model_inputs, k_per_iteration, la_layers_config
        )

    def get_maxinput_weights_fn(large_activations):
        return get_topk_maxinput_weights(large_activations, k_per_iteration)

    return compute_maxactivation_dynamics(
        model,
        model_inputs,
        get_activations_fn,
        get_maxinput_weights_fn,
        eval_fn,
        n_iterations,
    )


def get_activation_dynamics_maxinputglobal_weights(
    model,
    model_inputs,
    k_per_iteration=1,
    eval_fn=None,
    n_iterations=100,
    la_layers_config: LALayersConfig | None = None,
):
    def get_activations_fn(model, model_inputs):
        return get_topk_activations(
            model, model_inputs, k_per_iteration, la_layers_config
        )

    def get_maxinput_weights_fn(large_activations):
        return get_topk_maxinput_weights_global(large_activations, k_per_iteration)

    return compute_maxactivation_dynamics(
        model,
        model_inputs,
        get_activations_fn,
        get_maxinput_weights_fn,
        eval_fn,
        n_iterations,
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
        idx_j = la.idx[-1]
        idx_k_arr = torch.argsort(torch.abs(la.inputs), descending=True)
        for idx_k in idx_k_arr:
            idx_k = int(idx_k)
            idx = (idx_k, idx_j)
            if la.weights_transposed:
                idx = (idx_j, idx_k)

            weight_val = la.weights[idx_k]
            if weight_val != 0:
                break

        topk_weights.append(
            WeightInfo(
                layer_name=la.layer_name,
                idx=idx,
                activation_value=float(la.value),
                weight_value=la.weights[idx_k].detach().cpu(),
                # full_weight_shape=la.full_weight_shape,
            )
        )
    return topk_weights


def get_topk_maxinput_weights_global(
    large_activations: list[SingleLargeActivationInfo], n_topk_weights: int
):
    topk_weights = []

    topk_inputs = []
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
        idx = (idx_k, la.idx[-1])
        if la.weights_transposed:
            idx = (la.idx[-1], idx_k)
        weight_val = la.weights[idx_k].detach().cpu()
        if weight_val == 0:
            continue
        topk_weights.append(
            WeightInfo(
                layer_name=la.layer_name,
                idx=idx,
                activation_value=val,
                weight_value=weight_val,
                # full_weight_shape=la.full_weight_shape,
            )
        )
        n_weights_added += 1
    print("topk_weights: ", topk_weights)
    return topk_weights


def get_zeroing_weights_global(large_activations: list[SingleLargeActivationInfo]):
    all_influential_weights = []
    for la in large_activations:
        influence = get_weights_influence(la.inputs, la.weights)
        for k, v in influence.items():
            idx_j = la.idx[-1]
            idx_k = int(k)
            idx = (idx_k, idx_j)
            if la.weights_transposed:
                idx = (idx_j, idx_k)
            weight_info = WeightInfo(
                layer_name=la.layer_name,
                idx=idx,
                activation_value=float(la.value),
                weight_value=la.weights[idx_k].detach().cpu(),
                influence=float(v),
                # full_weight_shape=la.full_weight_shape,
            )
            all_influential_weights.append(weight_info)

    all_influential_weights.sort(key=lambda x: x.influence, reverse=True)
    return all_influential_weights


def get_topk_influential_weights_global(
    large_activations: list[SingleLargeActivationInfo], n_topk_weights: int
):
    all_influential_weights = []
    for la in large_activations:
        influence = get_weights_influence(la.inputs, la.weights)
        for k, v in influence.items():
            idx_j = la.idx[-1]
            idx_k = int(k)
            idx = (idx_k, idx_j)
            if la.weights_transposed:
                idx = (idx_j, idx_k)
            weight_info = WeightInfo(
                layer_name=la.layer_name,
                idx=idx,
                activation_value=float(la.value),
                weight_value=la.weights[idx_k].detach().cpu(),
                influence=float(v),
                # full_weight_shape=la.full_weight_shape,
            )
            log.debug(f"weight_info: {weight_info}")
            all_influential_weights.append(weight_info)

    all_influential_weights.sort(key=lambda x: x.influence, reverse=True)
    topk_influential_weights = all_influential_weights[:n_topk_weights]
    return topk_influential_weights


def get_topk_influential_weights(
    large_activations: list[SingleLargeActivationInfo], n_topk_weights: int
):
    topk_influential_weights = []
    # print("large_activations: ", large_activations)
    for la in large_activations:
        # print("la: ", la)
        # print("la.inputs: ", len(la.inputs))
        # print("la.weights: ", len(la.weights))
        influence = get_weights_influence(la.inputs, la.weights)
        # print("influence: ", influence)

        for k, v in influence.items():
            idx_j = la.idx[-1]
            idx_k = int(k)
            idx = (idx_k, idx_j)
            if la.weights_transposed:
                idx = (idx_j, idx_k)

            weight_info = WeightInfo(
                layer_name=la.layer_name,
                idx=idx,
                activation_value=float(la.value),
                weight_value=la.weights[idx_k].detach().cpu(),
                influence=float(v),
                # full_weight_shape=la.full_weight_shape,
            )
            log.debug(f"weight_info: {weight_info}")
            topk_influential_weights.append(weight_info)
            if len(topk_influential_weights) >= n_topk_weights:
                break

        if len(topk_influential_weights) >= n_topk_weights:
            break

    # print("topk_influential_weights: ", topk_influential_weights)

    topk_influential_weights.sort(key=lambda x: x.influence, reverse=True)
    return topk_influential_weights


def get_influential_weights(
    large_activations,
    rest_activation_threshold=0,
):
    all_influential_weights = []
    for la in large_activations:
        influence = get_weights_influence(
            la.inputs, la.weights, rest_activation_threshold
        )

        for k, v in influence.items():
            idx_j = la.idx[-1]
            idx_k = int(k)
            idx = (idx_k, idx_j)
            if la.weights_transposed:
                idx = (idx_j, idx_k)
            weight_info = WeightInfo(
                layer_name=la.layer_name,
                idx=idx,
                activation_value=float(la.value),
                weight_value=la.weights[idx_k].detach().cpu(),
                influence=float(v),
                # full_weight_shape=la.full_weight_shape,
            )
            all_influential_weights.append(weight_info)

    all_influential_weights.sort(key=lambda x: x.influence, reverse=True)
    return all_influential_weights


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
                # full_weight_shape=la.full_weight_shape,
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
    argmax_flattened = torch.argmax(arr.abs().flatten())
    return tuple(map(int, torch.torch.unravel_index(argmax_flattened, arr.shape)))


def get_topk_activations(
    model, model_inputs, n_topk, la_layers_config: LALayersConfig | None = None
):
    def get_activations_idxs_fn(activations):
        # argsort works for any K but it's complexity is O(n log n)
        n_tokens = activations.shape[1]
        out_abs = activations.flatten().abs()
        # out_abs = activations.flatten()

        # out_abs = activations.abs()
        k_to_get = n_topk * n_tokens
        if k_to_get <= out_abs.shape[0]:
            out_top_K = torch.topk(out_abs.flatten(), k=k_to_get)
            out_top_K_idxs = out_top_K.indices
            # out_top_K_vals = out_top_K.values
        else:
            out_top_K_idxs = torch.argsort(out_abs.flatten(), descending=True)[
                :k_to_get
            ]
        # print(f"====out_top_K_idxs: {out_top_K_idxs}")
        return out_top_K_idxs

    activations_info = get_activations_info(
        model, model_inputs, get_activations_idxs_fn, la_layers_config
    )

    activations_info.large_activations = filter_repeating_activations(
        activations_info.large_activations
    )
    # log.info(f"large activations sorted?: {sorted(activations_info.large_activations, key=lambda x: x.value, reverse=True)}")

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


def get_large_activation(name, activations, inputs, weights, idx):
    weights_transposed = not (weights.shape[0] == inputs.shape[-1])
    if weights_transposed:
        la_weights = weights[idx[-1], :].detach().cpu()
    else:
        la_weights = weights[:, idx[-1]].detach().cpu()

    la_inputs = inputs[tuple(idx[:-1])].detach().cpu()
    la_value = activations[tuple(idx)].detach().cpu()
    idx = idx.detach().cpu()
    # massive_activation_ij = np.sum(input_row_i * weight_row_j)
    # input_row_idx = out_max_idxs[1] # index of input row that is used in computation of the ouput value
    # weight_row_idx = out_max_idxs[2] # it's column in matmul but we multiply by W.T, so it's row in the original weights
    # to find superweights, we need to find k=argmax(abs(input_row_i))
    # then, weights[j,k] is a superweight, and weights[j,:] is a massive weights row
    # massive_weights_idxs[name] = out_max_idxs

    # it's useful for checking correctness during implementation,
    # but it breaks on fp16
    # if weights_transposed:
    #     out_computed = inputs @ weights.T
    # else:
    #     out_computed = inputs @ weights
    # max_diff_with_computed = torch.abs(
    #     out_computed.flatten() - activations.flatten()
    # ).max()
    # computed_la_value = cur_weights.flatten() @ cur_inputs.flatten()
    # diff = torch.abs(la_value - computed_la_value)
    # assert_info = f"activation: {la_value}, computed activation: {computed_la_value}, diff: {diff}, max_diff_with_computed: {max_diff_with_computed}"
    # assert diff < max_diff_with_computed + 1e-2, assert_info

    res = SingleLargeActivationInfo(
        layer_name=name,
        idx=idx,
        weights=la_weights,
        inputs=la_inputs,
        value=la_value,
        weights_transposed=weights_transposed,
        # full_weight_shape=weights.shape,
    )
    # log.info(f"created la: {res}")
    if np.any(np.array(la_weights) == 0):
        log.debug(
            f"========================= some weights are zero on activation: {res}"
        )
    return res


def get_activations_info(
    model_wrapper: ModelWrapper,
    model_inputs,
    get_activations_idxs_fn,
    la_layers_config: LALayersConfig | None = None,
):
    # Register hooks on MLP (feed-forward) output layers
    maxabs_all_layers_activations = {}

    def get_maxabs_all_layers_hook(name):
        def hook_fn(module, input, output):
            activations = output.detach().cpu()
            maxabs_all_layers_activations[name] = activations.abs().max()

        return hook_fn

    la_hook_activations = {}
    la_hook_weights = {}
    la_hook_inputs = {}

    def get_large_activations_hook(name):
        def hook_fn(module, input, output):
            # Get device for materialization if needed
            device = next(module.parameters()).device
            log.debug(f"Module device: {device}")

            # Get tensors and move to CPU
            activations = output
            inputs = input[0]

            la_hook_activations[name] = activations
            la_hook_inputs[name] = inputs

            if hasattr(module, "weight"):
                weights = module.weight
                la_hook_weights[name] = weights
                log.debug(
                    f"weights shape: {weights.shape}; weights dtype: {weights.dtype}"
                )

            # np.save(f"{DUMP_DIR}/activations_{name}.npy", activations.cpu().numpy())
            # np.save(f"{DUMP_DIR}/weights_{name}.npy", weights.cpu().numpy())
            # np.save(f"{DUMP_DIR}/inputs_{name}.npy", inputs.cpu().numpy())
            log.debug(f"inputs shape: {inputs.shape}; inputs dtype: {inputs.dtype}")
            log.debug(
                f"output shape: {activations.shape}; output dtype: {activations.dtype}"
            )

        return hook_fn

    hooks = []

    if la_layers_config is None:
        la_layers_config = LALayersConfig(layer_type=LALayerType.MLP_UP_PROJ)
    blocks_to_hook = la_layers_config.get_blocks_to_hook(len(model_wrapper.blocks))

    # register hooks
    for i, block in enumerate(model_wrapper.blocks):
        # layer_name = f"block_{i}"
        layer_name = f"{i}"

        for sublayer_name, sublayer in block.named_modules():
            # I'm not sure if it's possible to also compute large activations
            # inside of the attention mechanism without writing a lot of code,
            # so we work only with linear layers
            if isinstance(sublayer, nn.Linear):
                full_layer_name = f"{layer_name}.{sublayer_name}"
                hooks.append(
                    sublayer.register_forward_hook(
                        get_maxabs_all_layers_hook(full_layer_name)
                    )
                )

        if i not in blocks_to_hook:
            continue

        layer_to_hook_arr = la_layers_config.get_layers_to_hook(model_wrapper)
        log.info(f"layer_to_hook_arr: {layer_to_hook_arr}")

        for layer_to_hook in layer_to_hook_arr:
            hook_layer_name = layer_name
            if layer_to_hook.layer:
                hook_layer_name = f"{layer_name}.{layer_to_hook.layer}"
            layer = getattr(block, layer_to_hook.layer)

            if not layer_to_hook.sublayer:
                raise ValueError(f"sublayer is not set")

            hook_layer_name = f"{hook_layer_name}.{layer_to_hook.sublayer}"
            layer = getattr(layer, layer_to_hook.sublayer)
            if layer.weight.is_meta:
                log.info(f"META TENSOR DETECTED: {hook_layer_name}")
            log.info(f"layer: {layer}")
            hooks.append(
                layer.register_forward_hook(get_large_activations_hook(hook_layer_name))
            )
    log.info(f"inferencing with inputs: {model_inputs}")

    # if not os.path.exists(DUMP_DIR):
    #     os.makedirs(DUMP_DIR, exist_ok=True)

    model_wrapper.model.eval()
    with torch.no_grad():
        _ = model_wrapper.model(**model_inputs)

    large_activations: list[SingleLargeActivationInfo] = []
    match la_layers_config.layer_type:
        case (
            LALayerType.MLP_DOWN_PROJ
            | LALayerType.MLP_UP_PROJ
            | LALayerType.MLP_UP_PROJ_AND_GATE_INDEPENDENT
            | LALayerType.ATTN_OUT_PROJ
            | LALayerType.ATTN_V_PROJ
            | LALayerType.ATTN_K_PROJ
            | LALayerType.ATTN_Q_PROJ
            | LALayerType.ATTN_KQVO__MLP_UP_DOWN__INDEPENDENT
        ):
            for name, activations in la_hook_activations.items():
                inputs = la_hook_inputs[name]
                weights = la_hook_weights[name]
                log.info(f"activations shape: {activations.shape}")
                activations_argmax = argmax_multidim(activations)
                log.info(f"activations_argmax: {activations_argmax}")
                # log.info(f"inputs shape: {inputs.shape}")
                # log.info(f"activations shape: {activations.shape}; activations_argmax shape: {activations_argmax.shape}")
                token_argmax = activations_argmax[1]
                activations = activations[:, token_argmax : token_argmax + 1, :]
                inputs = inputs[:, token_argmax : token_argmax + 1, :]

                log.info(f"activations shape: {activations.shape}")
                log.info(f"inputs shape: {inputs.shape}")

                la_idxs_onedim = get_activations_idxs_fn(activations)
                la_idxs = torch.stack(
                    torch.unravel_index(la_idxs_onedim, activations.shape), dim=1
                )
                log.info(f"processing layer {name}; n_la_idxs: {len(la_idxs)}")
                for idx in la_idxs:
                    # we take maximum along all input tokens
                    la = get_large_activation(name, activations, inputs, weights, idx)
                    large_activations.append(la)
        case LALayerType.MLP_UP_PROJ_AND_GATE_SAME_ACTIVATION:
            pass

    # activations_by_layers = []
    # for name, activations in la_hook_activations_vals.items():
    #     activations_by_layers.append(activations.cpu().numpy())
    #     print(
    #         f"name: {name}, shape: {activations.shape}, max abs: {activations.abs().max()}"
    #     )

    # activations_by_layers = np.array(activations_by_layers)
    # print(f"activations_by_layers: {get_array_info(activations_by_layers)}")
    # print(
    #     f"activations_by_layers (abs): {get_array_info(np.abs(activations_by_layers))}"
    # )

    # Remove hooks
    for h in hooks:
        h.remove()

    large_activations_sorted = sorted(
        large_activations, key=lambda x: torch.abs(x.value), reverse=True
    )
    max_a_layer_name, max_a_all_layers = max(
        maxabs_all_layers_activations.items(), key=lambda x: x[1]
    )
    log.info(
        f"max activation across ALL layers: {max_a_layer_name} = {max_a_all_layers}"
    )
    return ActivationInfo(
        large_activations=large_activations_sorted,
        all_activations=la_hook_activations,
        maxabs_all_layers_activations=maxabs_all_layers_activations,
    )


# TODO? save LayerAccess in WeightInfo or figure out access weights by their names
def transform_weights(
    model_wrapper: ModelWrapper, weightinfo_arr: list[WeightInfo], transform_fn
):
    # Get the correct blocks based on model architecture
    # Handle different model wrapping cases

    for weightinfo in weightinfo_arr:
        # print("transforming weight: ", weightinfo)
        # parts = weightinfo.layer_name.split(".")

        layer = model_wrapper.get_layer_by_name(weightinfo.layer_name)
        log.debug(f"layer {weightinfo.layer_name}: {layer}")
        log.debug(
            f"layer.weight.shape: {layer.weight.shape}; weightinfo.idx: {weightinfo.idx}"
        )

        with torch.no_grad():
            # WARNING: if you implement something new,
            # check that the model weight and passed weight values are the same
            # before transformation is applied
            # This condition will hold only if we collected WeightInfos automatically
            # (they were not created manually) and the corresponding weights were not modified
            # after we collected WeihtInfos
            log.debug(f"model weight value: {layer.weight[weightinfo.idx]}")
            log.debug(f"weight value:       {weightinfo.weight_value}")
            log.debug(f"f(weight value):    {transform_fn(weightinfo.weight_value)}")
            layer.weight[weightinfo.idx] = transform_fn(weightinfo.weight_value)

    # should I return it? I modify the model in place anyway
    return model_wrapper


def remove_weights_from_model(model, weightinfo_arr: list[WeightInfo]):
    log.info(f"removing {len(weightinfo_arr)} weights from model")

    def transform_fn(x):
        return 0

    return transform_weights(model, weightinfo_arr, transform_fn)


def restore_weights_to_model(model, weightinfo_arr: list[WeightInfo]):
    log.info(f"restoring {len(weightinfo_arr)} weights to model")

    def transform_fn(x):
        return x

    return transform_weights(model, weightinfo_arr, transform_fn)
