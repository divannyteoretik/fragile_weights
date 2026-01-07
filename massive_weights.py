from __future__ import annotations

from curses import curs_set
import os
from abc import ABC, abstractmethod

from collections import defaultdict

import numpy as np
import enum
import copy
import time
import torch
import torch.nn as nn
from dataclasses import dataclass

from transformers import AutoModelForCausalLM, AutoTokenizer, Gemma3ForCausalLM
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
from transformers.models.gpt_oss.modeling_gpt_oss import GptOssRMSNorm
from transformers.models.gpt_oss.modeling_gpt_oss import GptOssExperts, GptOssTopKRouter
from transformers.models.smollm3.modeling_smollm3 import SmolLM3RMSNorm


# TODO: split this module into smaller modules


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

from util import log
import util

from global_config import (
    MAX_TOKENS_TO_CHECK,
    SAVE_MAXTOKEN_DATA_ONLY,
    USE_COMPILED_MODEL,
    LOG_MAX_ACTIVATION_INFO,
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

    # TODO: handle more complex activation selection strategies
    # we probably should have a different enum for other strategies
    # Examples:
    #
    # find the argmax(abs(up*gate)) activation, and remove the corresponding weights
    # from up and gate
    # MLP_UP_AND_GATE_SAME_ACTIVATION = enum.auto()

    # find argmax(abs(norm(pre_attn_layer))) and remove the corresponding weights
    # from out
    # ATTN_VIA_NORM = enum.auto()

    # find argmax(attn_out_proj + mlp_down_proj) and remove the corresponding weights
    # ATTN_O_AND_MLP_DOWN_SAME_ACTIVATION = enum.auto()

    # TODO: separate implementation-agnostic layer types (ATTN_something/MLP_something, ...)
    # and implementation-specific layer types (Linear, LayerNorm, GptOssExperts, ...)
    # and fix gpt oss experts hook
    GPT_OSS_EXPERTS = enum.auto()
    GPT_OSS_ROUTER = enum.auto()


@dataclass
class SingleLargeActivationInfo:
    # Used for accessing activations in the model: it's passed to WeightInfo,
    # and then used in ModelWrapper.transform_weights
    layer_name: str

    # Used to filter repeated activations. Necessary when multiple layers are fused into
    # one (e.g., kqv_proj)
    # Also might be used for accessing activations on serialized experiment data (i.e., for plots)
    layer_type: LALayerType
    block_idx: int

    # index in the LALayerData (e.g., model_blocks_data[0].layers[LALayerType.MLP_DOWN].tensors['weight'])
    # WARNING: it can't be used for accessing activations in the original model tensor
    # (e.g., '0.mlp.down_proj'). We have to add offset to get the index in the original model tensor.
    idx: list[int]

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

    def __str__(self):
        return f"LargeActivationInfo(layer_name={self.layer_name}, layer_type={self.layer_type}, value={self.value}, idx={self.idx}, weights_transposed={self.weights_transposed})"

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
        assert inputs.shape == weights.shape, (
            f"inputs.shape: {inputs.shape}, weights.shape: {weights.shape}"
        )
        inputs = inputs.flatten()
        weights = weights.flatten()
        weights_influence = {}

        if self.is_one_dimensional_weight:
            # handling layernorm
            # it's something like `output = fn(input) * weight`
            # so if we have a large activation at output[la_idx] we have to remove single weight
            # at la_idx
            log.info(f"la: {self}")
            res = [
                WeightInfo(
                    layer_name=self.layer_name,
                    type="weight",
                    idx=self.get_full_weight_index(self.idx[-1]),
                    activation_value=float(self.value),
                    weight_value=self.weights[self.idx[-1]].detach().cpu(),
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
                activation_idx=self.idx,
            )
            res.append(weight_info)

        if get_biases and self.bias and bias_has_same_sign_as_output:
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
                activation_idx=self.idx,
            )
            res.append(bias_info)

        res.sort(key=lambda x: x.influence, reverse=True)
        return res


@dataclass
class ActivationInfo:
    large_activations: list[SingleLargeActivationInfo]
    activation_layers: dict


@dataclass
class WeightInfo:
    layer_name: str
    activation_idx: tuple  # to count number of affected (e.g., removed) activations
    type: str  # 'weight' or 'bias'
    idx: tuple[int, int] | int
    activation_value: torch.Tensor
    weight_value: torch.Tensor
    influence: float | None = None


# TODO: hook layers via sublayers (not by iterating over blocks)
# so we can hook the first normalization layer that goes before blocks
class ModelWrapper:
    # We define map in "reverse" way (original layer name -> layer types)
    # so we have order in cases when multiple layers are joined together
    # We could define it like a usual dict in (layer type -> original layer name),
    # and then compute "reverse" array as below, but we still would need to define
    # the layers order ([k,q,v] or [up, gate]) in this case.
    REVERSE_LAYER_MAP = {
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
            # TODO: check if it's correct
            "final_layer_norm": [LALayerType.POST_FEEDFORWARD_NORM],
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
        # https://github.com/huggingface/transformers/blob/main/src/transformers/models/phi3/modeling_phi3.py#L60
        "phi3": {
            "self_attn.qkv_proj": [
                LALayerType.ATTN_Q,
                LALayerType.ATTN_K,
                LALayerType.ATTN_V,
            ],
            "self_attn.o_proj": [LALayerType.ATTN_OUT],
            "post_attention_layernorm": [LALayerType.POST_ATTN_NORM],
            "input_layernorm": [LALayerType.INPUT_NORM],
            "mlp.gate_up_proj": [LALayerType.MLP_UP, LALayerType.MLP_GATE],
            "mlp.down_proj": [LALayerType.MLP_DOWN],
        },
        "mixtral": {
            "self_attn.k_proj": [LALayerType.ATTN_K],
            "self_attn.q_proj": [LALayerType.ATTN_Q],
            "self_attn.v_proj": [LALayerType.ATTN_V],
            "self_attn.o_proj": [LALayerType.ATTN_OUT],
            "post_attention_layernorm": [LALayerType.POST_ATTN_NORM],
            "input_layernorm": [LALayerType.INPUT_NORM],
            # "block_sparse_moe.experts.w1": [LALayerType.MLP_UP],
            # "block_sparse_moe.experts.w3": [LALayerType.MLP_GATE],
            # "block_sparse_moe.experts.w2": [LALayerType.MLP_DOWN],
            "block_sparse_moe.gate": [LALayerType.MOE_GATE],
        },
        "gpt_oss": {
            "self_attn.k_proj": [LALayerType.ATTN_K],
            "self_attn.q_proj": [LALayerType.ATTN_Q],
            "self_attn.v_proj": [LALayerType.ATTN_V],
            "self_attn.o_proj": [LALayerType.ATTN_OUT],
            "post_attention_layernorm": [LALayerType.POST_ATTN_NORM],
            "input_layernorm": [LALayerType.INPUT_NORM],
            # TODO: separate implementation-agnostic layer types (ATTN_something/MLP_something, ...)
            # and implementation-specific layer types (Linear, LayerNorm, GptOssExperts, ...)
            # and fix gpt oss experts hook
            # https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt_oss/modeling_gpt_oss.py#L61
            # we have to hook GptOssExperts and
            # "mlp.experts": [LALayerType.GPT_OSS_EXPERTS],
            # "mlp.experts.router": [LALayerType.GPT_OSS_ROUTER],
        },
    }

    # WARNING: experts code probably will not work with other models that have
    # yet another experts structure: it might work with mixtral and it should
    # work with qwen3 moe
    # https://github.com/huggingface/transformers/blob/main/src/transformers/models/mixtral/modeling_mixtral.py
    # block_sparse_moe.gate
    # block_sparse_moe.experts.[expert_idx].w1
    # block_sparse_moe.experts.[expert_idx].w2
    # block_sparse_moe.experts.[expert_idx].w3
    for expert_idx in range(8):
        REVERSE_LAYER_MAP["mixtral"][f"block_sparse_moe.experts.{expert_idx}.w1"] = [
            LALayerType.MLP_UP
        ]
        REVERSE_LAYER_MAP["mixtral"][f"block_sparse_moe.experts.{expert_idx}.w2"] = [
            LALayerType.MLP_DOWN
        ]
        REVERSE_LAYER_MAP["mixtral"][f"block_sparse_moe.experts.{expert_idx}.w3"] = [
            LALayerType.MLP_GATE
        ]

    REVERSE_LAYER_MAP["gemma"] = copy.deepcopy(REVERSE_LAYER_MAP["llama"])

    REVERSE_LAYER_MAP["gemma2"] = copy.deepcopy(REVERSE_LAYER_MAP["llama"])
    REVERSE_LAYER_MAP["gemma2"]["post_feedforward_layernorm"] = [
        LALayerType.POST_FEEDFORWARD_NORM
    ]
    REVERSE_LAYER_MAP["gemma2"]["pre_feedforward_layernorm"] = [
        LALayerType.PRE_FEEDFORWARD_NORM
    ]

    REVERSE_LAYER_MAP["gemma3_text"] = copy.deepcopy(REVERSE_LAYER_MAP["llama"])
    REVERSE_LAYER_MAP["gemma3_text"]["post_feedforward_layernorm"] = [
        LALayerType.POST_FEEDFORWARD_NORM
    ]
    REVERSE_LAYER_MAP["gemma3_text"]["pre_feedforward_layernorm"] = [
        LALayerType.PRE_FEEDFORWARD_NORM
    ]
    REVERSE_LAYER_MAP["gemma3_text"]["self_attn.k_norm"] = [LALayerType.K_NORM]
    REVERSE_LAYER_MAP["gemma3_text"]["self_attn.q_norm"] = [LALayerType.Q_NORM]

    REVERSE_LAYER_MAP["qwen3"] = copy.deepcopy(REVERSE_LAYER_MAP["llama"])
    REVERSE_LAYER_MAP["qwen3"]["self_attn.k_norm"] = [LALayerType.K_NORM]
    REVERSE_LAYER_MAP["qwen3"]["self_attn.q_norm"] = [LALayerType.Q_NORM]

    REVERSE_LAYER_MAP["olmo"] = copy.deepcopy(REVERSE_LAYER_MAP["llama"])
    REVERSE_LAYER_MAP["mistral"] = copy.deepcopy(REVERSE_LAYER_MAP["llama"])
    REVERSE_LAYER_MAP["smollm3"] = copy.deepcopy(REVERSE_LAYER_MAP["llama"])

    DEFAULT_TOKENDIM_MAP = {m: 1 for m in REVERSE_LAYER_MAP.keys()}
    # WHY, google? I understand that it's -2 for all gemma3 layers
    # instead of "1 but sometimes it's 0", but it's still doesn't
    # look right, given that it's 1 for all other models, including other
    # gemma models
    DEFAULT_TOKENDIM_MAP["gemma3_text"] = -2

    # we take it via EXPERTS_BLOCK_PREFIX.get(model_type, None), so we don't
    # need to specify expert blocks on models without experts
    EXPERTS_INFO = {"mixtral": {"prefix": "block_sparse_moe.experts", "n_experts": 8}}

    def __init__(
        self, checkpoint, dtype=torch.bfloat16, device_map=None, use_cache=True
    ):
        self.checkpoint = checkpoint
        self.dtype = dtype
        self.device_map = device_map
        self.use_cache = use_cache
        self.reload_model()
        if USE_COMPILED_MODEL:
            self.recompile_model()

        log.info(f"n_blocks: {len(self.blocks)}")

    def reload_model(self):
        self._model_original = self.load_model()
        self.model_type = str(self._model_original.config.model_type)
        self.init_model_info()

    def recompile_model(self):
        start_time = time.time()
        self.compiled_model = torch.compile(
            self._model_original, mode="reduce-overhead", fullgraph=True
        )
        end_time = time.time()
        log.info(f"============= torch.compile time: {end_time - start_time} seconds")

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
        self.reverse_layer_map = self.REVERSE_LAYER_MAP[self.model_type]
        self.default_tokendim = self.DEFAULT_TOKENDIM_MAP[self.model_type]

    # WARNING: I can't make device_map="auto" work (transformers>=4.51.3): the results
    # are different from launch to launch  even with the same seed.
    # Meanwhile I get the same results with a single cpu/gpu
    def load_model(self):
        checkpoint = self.checkpoint
        device_map = self.device_map
        dtype = self.dtype
        if "gemma-3" in checkpoint:
            if dtype != torch.bfloat16:
                log.warning(f"IGNORING dtype={dtype} for gemma-3 models")
            model = Gemma3ForCausalLM.from_pretrained(
                checkpoint,
                torch_dtype=torch.bfloat16,
                device_map=device_map,
                use_cache=self.use_cache,
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                checkpoint,
                # torch_dtype=torch.float16,
                torch_dtype=dtype,
                device_map=device_map,
                use_cache=self.use_cache,
            )

        if device_map is None:
            device = "cpu"
            if torch.cuda.is_available():
                device = "cuda"
            if torch.backends.mps.is_available():
                device = "mps"
            model.to(device)
        return model

    # WARNING: it kind of works since we care only about topk selection
    # (see la_selection_algorithms.py, get_topk_activations_idxs) and
    # about qualitative info about max LA token dim (was the largest activation
    # always at the first token?). Sometimes we select `batch` dimension,
    # and not `token` dimension (in MLP layers?) but since batch_size is always 1
    # in our experiments, it doesn't significantly affect the results
    # TODO: go over all layers in all models (uncomment logs in the hook functions)
    # and make dict of layer_name -> token_dim, where token_dim might be None
    # I suspect that we don't have tokendim only when activations_ndim == 2
    # but I'm not sure
    def get_tokendim(self, activations_ndim: int):
        assert activations_ndim >= 2, "activations_ndim must be >= 2"
        if activations_ndim == 2:
            return 0
        return self.default_tokendim

    def get_layer_by_name(self, layer_name: str, base_module=None):
        layer = self.blocks if base_module is None else base_module
        attrs = layer_name.split(".")
        for attr in attrs:
            if attr.isdigit():
                layer = layer[int(attr)]
            else:
                layer = getattr(layer, attr)
        return layer

    def transform_weights(self, weightinfo_arr: list[WeightInfo], transform_fn):
        # Get the correct blocks based on model architecture
        # Handle different model wrapping cases

        max_n_logged_weights = 10
        n_logged_weights = min(len(weightinfo_arr), max_n_logged_weights)
        log.info(
            f"weightinfo_arr (top {n_logged_weights}): {weightinfo_arr[:n_logged_weights]}"
        )

        for weightinfo in weightinfo_arr:
            layer = self.get_layer_by_name(weightinfo.layer_name)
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

                w_descr = (weightinfo.layer_name, weightinfo.idx)
                # log.info(f"{w_descr}: model weight value: {model_weight_value}")
                # log.info(f"{w_descr}: weight value:       {weightinfo.weight_value}")
                # log.info(f"{w_descr}: f(weight value):    {transform_fn(weightinfo)}")

                if weightinfo.type == "weight":
                    layer.weight[weightinfo.idx] = transform_fn(weightinfo)
                elif weightinfo.type == "bias":
                    layer.bias[weightinfo.idx] = transform_fn(weightinfo)
                else:
                    raise ValueError(f"Unknown weight type: {weightinfo.type}")

        if USE_COMPILED_MODEL:
            self.recompile_model()

    def remove_weights(self, weightinfo_arr: list[WeightInfo]):
        log.info(f"removing {len(weightinfo_arr)} weights from model")

        def transform_fn(weightinfo):
            if "gemma" in self.model_type and "norm" in weightinfo.layer_name:
                # they multiply by (1 + weight), not by weight
                # so we zeroing the corresponding activation by setting weight to -1
                return -1
            else:
                return 0

        return self.transform_weights(weightinfo_arr, transform_fn)

    def negate_weights(self, weightinfo_arr: list[WeightInfo]):
        log.info(f"negating {len(weightinfo_arr)} weights from model")

        def transform_fn(weightinfo):
            return -weightinfo.weight_value

        return self.transform_weights(weightinfo_arr, transform_fn)

    def restore_weights(self, weightinfo_arr: list[WeightInfo]):
        log.info(f"restoring {len(weightinfo_arr)} weights to model")

        def transform_fn(weightinfo):
            return weightinfo.weight_value

        return self.transform_weights(weightinfo_arr, transform_fn)


class LayerSelection(ABC):
    @abstractmethod
    def get_layers_idxs(
        self, model_activation_data: ModelActivationData
    ) -> list[LayerIdx]:
        pass


@dataclass
class LayerIdx:
    block_idx: int
    layer_type: LALayerType
    expert_block_idx: int | None = None


@dataclass
class SimpleLayerSelection(LayerSelection):
    layer_type: LALayerType
    # e.g., 0.5 means the first 50% of the blocks are hooked
    selection_ratio: float

    def get_layers_idxs(self, model_activation_data: ModelActivationData):
        n_total_blocks = len(model_activation_data.blocks)
        log.info(f"n_total_blocks in the model: {n_total_blocks}")
        n_hooked_blocks = int(np.round(n_total_blocks * self.selection_ratio))
        log.info(f"hooking the first {n_hooked_blocks} blocks")

        layer_idxs = []
        for layer_data in model_activation_data.traverse_layers():
            layer_idx = layer_data.layer_idx
            # log.info(f"layer_idx: {layer_idx}")
            if layer_idx.block_idx > n_hooked_blocks:
                # log.info(f"skipping layer {layer_idx} since it's after the {n_hooked_blocks}th block")
                continue
            if layer_idx.layer_type not in self.layer_type:
                # log.info(f"skipping layer {layer_idx} since it's not of type {self.layer_type}")
                continue
            layer_idxs.append(layer_idx)
            # log.info(f"adding layer {layer_idx} to the list")
        return layer_idxs


class SWlikeLayerTypeSelectionType(enum.Enum):
    # we return only layer type with the largest max activation even if we pass multiple layer types to get_layers_to_hook
    MAX_LAYER_TYPE_ONLY = enum.auto()

    # we return all layer types with the largest max activation, and might remove weights from multiple layer types in a single algorithm iteration
    ALL_LAYER_TYPES = enum.auto()


@dataclass
class SwLikeMaxActivationHelper:
    layer_idx: LayerIdx
    value: float  # or torch.something
    idx: int


# it's layer selection (block + layer type), but we keep this name for consistency with hyperparam search
@dataclass
class SWlikeLayerSelection(LayerSelection):
    layer_type: LALayerType
    selection_type: SWlikeLayerTypeSelectionType

    # get all max activations (for each block and layer type),
    # then find the first block on which the largest max activation is located, and return only this block and layer type
    def get_layers_idxs(self, model_activation_data: ModelActivationData):
        # TODO: try other strategies for selecting expert layers
        # now we get max from every usual layer and from one expert
        # and also max from every exper block
        # TODO: text experts code
        # firstly, we collect all max activations for each layer type
        all_max_activations = {layer_type: [] for layer_type in self.layer_type}
        n_blocks = len(model_activation_data.blocks)
        for layer_data in model_activation_data.traverse_layers():
            layer_idx = layer_data.layer_idx
            layer_type = layer_idx.layer_type
            if layer_type not in self.layer_type:
                continue
            # we don't need offset here since we put only a necessary "subtensor" with activations (tensor.chunk(...))
            # log.info(f"layer_data: {layer_data}")
            activation_tensor = layer_data.tensors["activations"].data
            argmax_idx = util.argmax_multidim(activation_tensor)
            max_val = activation_tensor[argmax_idx]
            log.info(f"argmax_idx: {argmax_idx}; argmax_val: {max_val}")
            # we don't care about tokens/blocks here: we need an index in the activation tensor
            for i, idx in enumerate(argmax_idx):
                if i == layer_data.token_dim:
                    continue
                if idx != 0:
                    argmax_idx = idx
                    break
            else:
                argmax_idx = 0
            # log.info(f"argmax_idx (internal): {argmax_idx}")
            max_activation_helper = SwLikeMaxActivationHelper(
                layer_idx=layer_idx, value=max_val, idx=argmax_idx
            )
            log.info(f"max activation helper: {max_activation_helper}")
            all_max_activations[layer_type].append(max_activation_helper)

        # then, we find the first block on which the largest max activation,
        # and return only this block

        largest_max_activation_value = 0
        largest_max_activation = None
        for layer_type, layer_type_max_activations in all_max_activations.items():
            max_activation = max(layer_type_max_activations, key=lambda x: abs(x.value))
            if abs(max_activation.value) > largest_max_activation_value:
                largest_max_activation_value = abs(max_activation.value)
                largest_max_activation = max_activation

        if self.selection_type == SWlikeLayerTypeSelectionType.MAX_LAYER_TYPE_ONLY:
            # remove all layer types except the one that contains the largest activation
            layer_type_with_max = largest_max_activation.layer_idx.layer_type
            cur_max_activations = all_max_activations[layer_type_with_max]
            all_max_activations = {layer_type_with_max: cur_max_activations}

        res_layer_idxs = []
        for layer_type, layer_type_max_activations in all_max_activations.items():
            layer_type_max_activations.sort(key=lambda x: abs(x.value), reverse=True)
            max_activation = layer_type_max_activations[0]

            log.info(f"{layer_type} global max: {max_activation}")
            first_block_with_same_dim_idx = defaultdict(lambda: n_blocks)

            max_layer_idx = None
            for ma in layer_type_max_activations:
                block_idx = ma.layer_idx.block_idx
                expert_block_idx = ma.layer_idx.expert_block_idx
                ma_index = (ma.idx, expert_block_idx)
                if ma.idx != max_activation.idx:
                    continue
                if block_idx < first_block_with_same_dim_idx[ma_index]:
                    first_block_with_same_dim_idx[ma_index] = block_idx
                    max_layer_idx = ma.layer_idx
            res_layer_idxs.append(max_layer_idx)
        return res_layer_idxs


# We get an aray of InferenceInfo as a result of one experiment
# If we remove weights once during an experiment, we get an array with a single InferenceInfo element
# We keep only (new) weights removed in this iteration, without weights removed in previous iterations
@dataclass
class InferenceInfo:
    input_tokens: list[int]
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


@dataclass
class ModelTensor:
    # we store data of the particular tensor (say, ATTN_K)
    # even if it's a part of the larger tensor in the model
    # (e.g., ATTN_K is a part of attn_qkv tensor)
    # This data is like a pointer: we don't copy the whole tensor,
    # and when we modify it, we modify the original model tensor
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

    layer_idx: LayerIdx

    # "weight"/"bias"/"activation" -> ModelTensor
    tensors: dict[str, ModelTensor]

    is_w_transposed: bool = False

    # if we have 20 tokens,
    # [1, 20, 1024] -> `1`
    # [1, 4, 20, 1024] -> `-1`
    token_dim: int | None = None

    # we take argmax of all activations and get idx on the token dimension
    # for example, if the activations.shape is [1, 20, 1024] and the maximum is [0, 1, 1023],
    # then the activation_argmax_tokenidx is `1`
    # if the activations.shape is [1, 4, 20, 1024] and the maximum is [0, 2, 3, 1023],
    # then the activation_argmax_tokenidx is `3`
    activation_argmax_tokenidx: int | None = None

    # max(abs(activations)), so we can log maximum across all activation layers
    # (even on blocks/layertypes where we don't remove activations)
    activation_maxabs: float | None = None


@dataclass
class ModelBlockLAData:
    layers: dict[LALayerType, list[LALayerData]]
    # for now, only one sub-block is supported (expert layers)
    expert_blocks: list[ModelBlockLAData] | None = None


class ModelActivationData:
    blocks: list[ModelBlockLAData]

    def __init__(
        self,
        model_wrapper: ModelWrapper,
        la_hook_info_arr: list[dict],
    ):
        self.la_hook_info_arr = la_hook_info_arr
        model_blocks_data = []
        self.model_wrapper = model_wrapper

        experts_info = self.model_wrapper.EXPERTS_INFO.get(
            self.model_wrapper.model_type, None
        )
        if experts_info:
            expert_prefix = experts_info["prefix"]
            n_experts = experts_info["n_experts"]

        for block_idx, la_hook_info in enumerate(la_hook_info_arr):
            expert_blocks = None
            if experts_info:
                expert_block_layers = [{} for _ in range(n_experts)]
            log.debug(f"block_idx: {block_idx}")
            block_layers = {}
            # log.info(f"la_hook_info: {util.get_dict_structure(la_hook_info)}")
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
                    log.info(f"name: {name} not in la_hook_info['sublayers']")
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
                else:
                    bias_val_arr = [None] * n_sublayers
                    bias_offset_arr = [None] * n_sublayers

                token_dim = model_wrapper.get_tokendim(len(activation_val_arr[0].shape))

                for i, sublayer in enumerate(sublayer_arr):
                    activations_val = activation_val_arr[i]

                    activations_maxabs = None
                    activation_argmax_tokenidx = None
                    if LOG_MAX_ACTIVATION_INFO:
                        activations_argmax = util.argmax_multidim(activations_val)
                        activations_maxabs = abs(activations_val[activations_argmax])
                        activation_argmax_tokenidx = activations_argmax[token_dim]

                    weights_val = w_val_arr[i]
                    bias_val = bias_val_arr[i]
                    inputs_val = inputs_val_arr[i]

                    weights_offset = w_offset_arr[i]
                    activation_offset = activation_offset_arr[i]
                    bias_offset = bias_offset_arr[i]
                    inputs_offset = inputs_offset_arr[i]

                    layer_idx = LayerIdx(block_idx=block_idx, layer_type=sublayer)
                    layer_data = LALayerData(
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
                        token_dim=token_dim,
                        activation_argmax_tokenidx=activation_argmax_tokenidx,
                        activation_maxabs=activations_maxabs,
                        layer_idx=layer_idx,
                    )
                    if experts_info and name.startswith(expert_prefix):
                        # log.info(f"name: {name}, expert_prefix: {expert_prefix}")
                        expert_suffix = name[len(expert_prefix) + 1 :]
                        # log.info(f"expert_suffix: {expert_suffix}")
                        # log.info(f"sublayer: {sublayer}")
                        expert_idx = int(expert_suffix.split(".")[0])
                        assert sublayer not in expert_block_layers[expert_idx]
                        layer_data.layer_idx.expert_block_idx = expert_idx
                        expert_block_layers[expert_idx][sublayer] = layer_data
                    else:
                        block_layers[sublayer] = layer_data

            if experts_info:
                expert_blocks = [
                    ModelBlockLAData(layers=exp_layers)
                    for exp_layers in expert_block_layers
                ]

            # log.info(f"============= block_layers: {block_layers}")
            # log.info(f"============= expert_blocks: {expert_blocks}")
            model_blocks_data.append(
                ModelBlockLAData(layers=block_layers, expert_blocks=expert_blocks)
            )

        self.blocks = model_blocks_data

    def filter_repeating_activations(
        self, activation_arr: list[SingleLargeActivationInfo]
    ):
        added_idxs = set()
        log.info(f"==================== filtering repeating activations")
        res = []

        for la in activation_arr:
            token_dim = la.token_dim
            idx_no_token = tuple(la.idx[:token_dim] + la.idx[token_dim + 1 :])
            activation_descr = (la.layer_type, la.block_idx, idx_no_token)
            log.debug(f"activation_descr: {activation_descr}, full idx: {la.idx}")
            if activation_descr in added_idxs:
                log.debug(
                    f"skipping repeating activation: {activation_descr}, full idx: {la.idx}"
                )
                continue
            added_idxs.add(activation_descr)
            res.append(la)
        return res

    def get_all_activations_data(
        self, maxtoken_only: bool = False, to_cpu: bool = False
    ):
        def get_layer_activations(
            layer_data: LALayerData,
            maxtoken_only: bool = True,
            to_cpu: bool = False,
        ):
            activations = layer_data.tensors["activations"].data
            if maxtoken_only:
                log.debug(f"getting maxtoken for {layer_data.layer_idx}")
                token_dim = self.model_wrapper.get_tokendim(len(activations.shape))
                activations = util.get_maxtoken_data(activations, token_dim=token_dim)
            if to_cpu:
                activations = activations.detach().cpu()
            return activations

        # for each block we have something like
        # {"layers": {NORM_SOMETHING: [...], ATTN_K: [...], },
        #  "experts": [{MLP_UP_PROJ: [...], MLP_DOWN_PROJ: [...], }],
        #             [{MLP_UP_PROJ: [...], MLP_DOWN_PROJ: [...], }],
        #             ...]
        # }
        res_blocks = [{"layers": {}, "experts": []} for _ in range(len(self.blocks))]
        for layer_data in self.traverse_layers():
            layer_idx = layer_data.layer_idx
            activations = get_layer_activations(layer_data, maxtoken_only, to_cpu)
            block_data = res_blocks[layer_idx.block_idx]
            if layer_idx.expert_block_idx is None:
                block_data["layers"][layer_idx.layer_type] = activations
            else:
                # it should work only because we traverse expert blocks in order
                if layer_idx.expert_block_idx == len(block_data["experts"]):
                    block_data["experts"].append({})
                block_data["experts"][layer_idx.expert_block_idx][
                    layer_idx.layer_type
                ] = activations
        return res_blocks

        # TODO: handle layers outside of blocks, too, e.g., the last norm in gemma3
        # we can make a dict for block and non-block layers:
        # {"blocks": res_blocks, "non_blocks": {"some_layer": [...], "another_layer": [...], }}
        return res_blocks

    def log_activations_maxabs_info(self):
        max_info_arr = []
        max_vals_arr = []
        for block_idx, block in enumerate(self.blocks):
            for layer_type, layer_data in block.layers.items():
                assert layer_data.activation_maxabs is not None
                cur_max_abs = float(layer_data.activation_maxabs.detach().cpu())
                log.debug(
                    f"{block_idx}_{layer_type} layer_data.activation_maxabs: {layer_data.activation_maxabs}"
                )
                max_info = (block_idx, str(layer_type), cur_max_abs)
                max_info_arr.append(max_info)
                max_vals_arr.append(cur_max_abs)

        max_info_sorted = sorted(max_info_arr, key=lambda x: x[2], reverse=True)
        log.info(f"top 10 large activations across ALL layers: {max_info_sorted[:10]}")

        aggregated_info = util.get_array_info(max_vals_arr)
        log.info(f"info about MAXIMUM activations across ALL layers: {aggregated_info}")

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
        return f"ModelActivationData(blocks={blocks_str})"

    def __repr__(self):
        return self.__str__()

    def get_la_from_layer(
        self,
        layer_data: LALayerData,
        get_activations_idxs_fn,
    ):
        large_activations = []

        layer_type = layer_data.layer_idx.layer_type
        block_idx = layer_data.layer_idx.block_idx
        expert_block_idx = layer_data.layer_idx.expert_block_idx

        # we don't copy data to cpu here
        activations = layer_data.tensors["activations"].data
        inputs = layer_data.tensors["inputs"].data

        la_idxs_onedim = get_activations_idxs_fn(layer_data)
        la_idxs = torch.stack(
            torch.unravel_index(la_idxs_onedim, activations.shape), dim=1
        )

        weights = layer_data.tensors["weights"].data
        biases = layer_data.tensors["biases"].data

        layer_name = layer_data.layer_name

        log.info(
            f"processing layer {layer_type} {layer_name}; n_la_idxs: {len(la_idxs)}; activations shape: {tuple(activations.shape)}"
        )

        activation_offset = layer_data.tensors["activations"].idx_offset

        weights_transposed = layer_data.is_w_transposed

        token_dim = layer_data.token_dim

        # here is how we get the indexes:
        # massive_activation_ij = np.sum(input_row_i * weight_row_j)
        # input_row_idx = out_max_idxs[1] # index of input row that is used in computation of the ouput value
        # weight_row_idx = out_max_idxs[2] # it's column in matmul but we multiply by W.T, so it's row in the original weights
        # to find superweights, we need to find k=argmax(abs(input_row_i))
        # then, weights[j,k] is a superweight, and weights[j,:] is a massive weights row

        for idx in la_idxs:
            idx = idx.detach().cpu()
            is_one_dimensional_weight = False
            if len(weights.shape) == 2:
                if weights_transposed:
                    la_weights = weights[idx[-1], :].detach().cpu()
                else:
                    la_weights = weights[:, idx[-1]].detach().cpu()
            elif len(weights.shape) == 1:
                is_one_dimensional_weight = True
                # WARNING: we take all weights for layernorms,
                # even though we should take only weights[idx[-1]]
                # TODO: fix this
                la_weights = weights.detach().cpu()
            else:
                raise ValueError(f"weights shape: {weights.shape}")

            la_inputs = inputs[tuple(idx[:-1])].detach().cpu()
            assert la_inputs.flatten().shape[0] == la_weights.flatten().shape[0], (
                f"la_inputs.flatten().shape: {la_inputs.flatten().shape}; la_weights.flatten().shape: {la_weights.flatten().shape}"
            )
            la_value = activations[tuple(idx)].detach().cpu()

            la_bias = None
            if biases is not None:
                la_bias = biases[idx[-1]].detach().cpu()

            la = SingleLargeActivationInfo(
                layer_name=layer_name,
                layer_type=layer_type,
                block_idx=block_idx,
                idx=tuple(idx.tolist()),
                weights=la_weights,
                bias=la_bias,
                inputs=la_inputs,
                value=la_value,
                weights_transposed=weights_transposed,
                offset=activation_offset[-1],
                is_one_dimensional_weight=is_one_dimensional_weight,
                expert_block_idx=expert_block_idx,
                token_dim=token_dim,
            )
            if torch.any(la_weights == 0):
                log.debug(f"some weights are zero on activation: {la}")
            large_activations.append(la)
        return large_activations

    def traverse_layers(self):
        for block_data in self.blocks:
            for layer_type, layer_data in block_data.layers.items():
                # if layer_type not in self.layer_types:
                #     continue
                # layer_idx = LayerIdx(block_idx=block_idx, layer_type=layer_type)
                yield layer_data

            expert_blocks = block_data.expert_blocks or []
            for expert_block_idx, expert_block_data in enumerate(expert_blocks):
                for layer_type, layer_data in expert_block_data.layers.items():
                    # if layer_type not in self.layer_types:
                    #     continue
                    # layer_idx = LayerIdx(block_idx=block_idx, expert_block_idx=expert_block_idx, layer_type=layer_type)
                    yield layer_data

    def get_layer(self, layer_idx: LayerIdx):
        block = self.blocks[layer_idx.block_idx]
        expert_idx = layer_idx.expert_block_idx
        if expert_idx is not None:
            return block.expert_blocks[expert_idx].layers[layer_idx.layer_type]
        else:
            return block.layers[layer_idx.layer_type]

    # TODO: LALayerType.MLP_UP_PROJ_AND_GATE_SAME_ACTIVATION
    def get_large_activations(
        self,
        get_activations_idxs_fn,
        layer_selection: LayerSelection,
    ):
        large_activations = []
        log.debug(f"n_blocks: {len(self.blocks)}")

        selected_layer_idx_arr = layer_selection.get_layers_idxs(self)
        log.info(f"selected layers: {selected_layer_idx_arr}")
        for layer_idx in selected_layer_idx_arr:
            layer_data = self.get_layer(layer_idx)
            large_activations.extend(
                self.get_la_from_layer(layer_data, get_activations_idxs_fn)
            )

        # so we add largest values first, and skip smaller one when we filter repeating activations
        # TODO: we can reduce computational complexity and remove this sorting by filtering each
        # layer separately. It will work if we receive activations in descending order of their values
        # for each layer. It's already the case for torch.topk, but I leave this sorting for now
        # just as a redundant operation
        log.info(f"sorting large activations by value")
        large_activations = sorted(
            large_activations, key=lambda x: abs(x.value), reverse=True
        )
        # WARNING: is it always necessary to filter repeating activations?
        size_before_filtering = len(large_activations)
        large_activations = self.filter_repeating_activations(large_activations)
        size_after_filtering = len(large_activations)
        log.info(
            f"size_before_filtering: {size_before_filtering}, size_after_filtering: {size_after_filtering}"
        )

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
    process_layer_activations_fn,
    la_layers_selection: LayerSelection,
):
    model_wrapper.model.eval()
    model_wrapper.model.requires_grad_(False)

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

            log.debug(f"{name} inp shape: {inputs.shape}; inputs dtype: {inputs.dtype}")
            log.debug(
                f"{name} out shape: {activations.shape}; output dtype: {activations.dtype}"
            )
            # log.info(f"{block_idx}.{name} max abs: {torch.max(torch.abs(activations))}")

        return hook_fn

    # def get_gpt_oss_experts_hook(block_idx, experts_name):
    #     def hook_fn(module, hidden_states, output):
    #         # TODO? Handle biases, handle up and gate
    #         # mlp_gate_name = f"{experts_name}.gate_up_proj"
    #         # mlp_up_name = f"{experts_name}.gate_up_proj"
    #         mlp_down_name = f"{experts_name}.down_proj"

    #         hidden_states = hidden_states.repeat(num_experts, 1)
    #         hidden_states = hidden_states.view(num_experts, -1, module.hidden_size)
    #         gate_up = (
    #             torch.bmm(hidden_states, module.gate_up_proj)
    #             + module.gate_up_proj_bias[..., None, :]
    #         )
    #         gate, up = gate_up[..., ::2], gate_up[..., 1::2]

    #         gate = gate.clamp(min=None, max=module.limit)
    #         up = up.clamp(min=-module.limit, max=module.limit)
    #         glu = gate * torch.sigmoid(gate * module.alpha)
    #         down_inputs = (up + 1) * glu
    #         next_states = torch.bmm(down_inputs, module.down_proj)
    #         la_hook_dict_arr[block_idx]["activations"][mlp_down_name] = next_states
    #         la_hook_dict_arr[block_idx]["inputs"][mlp_down_name] = down_inputs
    #         la_hook_dict_arr[block_idx]["weights"][mlp_down_name] = module.down_proj
    #         la_hook_dict_arr[block_idx]["biases"][mlp_down_name] = module.down_proj_bias
    #         la_hook_dict_arr[block_idx]["w_transposed"][mlp_down_name] = False
    #         la_hook_dict_arr[block_idx]["sublayers"][mlp_down_name] = [
    #             LALayerType.MLP_DOWN
    #         ]

    #         # next_states = next_states + module.down_proj_bias[..., None, :]
    #         # next_states = next_states.view(num_experts, batch_size, -1, module.hidden_size)
    #         # next_states = next_states * routing_weights.transpose(0, 1).view(num_experts, batch_size, -1)[..., None]
    #         # next_states = next_states.sum(dim=0)

    #     return hook_fn

    hooks = []

    # register hooks
    for block_idx, block in enumerate(model_wrapper.blocks):
        for sublayer_name, sublayer in block.named_modules():
            # I'm not sure if it's possible to also compute large activations
            # inside of the attention mechanism without writing a lot of code,
            # so we work mainly with linear and layernorm layers
            # log.info(f"============== sublayer: {sublayer}")
            if (
                isinstance(sublayer, nn.Linear)
                or isinstance(sublayer, pytorch_utils.Conv1D)
                or isinstance(sublayer, NORM_CLASSES)
                # TODO: fix gpt oss experts hook
                # or isinstance(sublayer, GptOssExperts)
            ):
                # current layer name is "{block_idx}"
                # log.info(f"================ adding hook to layer: {sublayer_name}")
                # full_layer_name = f"{block_idx}.{sublayer_name}"
                if isinstance(sublayer, GptOssExperts):
                    hooks.append(
                        sublayer.register_forward_hook(
                            get_gpt_oss_experts_hook(block_idx, sublayer_name)
                        )
                    )
                else:
                    hooks.append(
                        sublayer.register_forward_hook(
                            get_large_activations_hook(block_idx, sublayer_name)
                        )
                    )

    log.info(f"inferencing with inputs: {model_inputs}")

    with torch.no_grad():
        log.info(
            f"model_wrapper.model.device: {model_wrapper.model.device}; inputs device: {model_inputs['input_ids'].device}"
        )
        _ = model_wrapper._model_original(**model_inputs)

    model_activation_data = ModelActivationData(
        model_wrapper,
        la_hook_dict_arr,
    )
    log.debug(f"model_activation_data: {model_activation_data}")

    la_arr = []
    if get_activations_idxs_fn:
        la_arr = model_activation_data.get_large_activations(
            get_activations_idxs_fn, la_layers_selection
        )
        la_arr = sorted(la_arr, key=lambda x: torch.abs(x.value), reverse=True)

    if process_layer_activations_fn:
        la_arr = process_layer_activations_fn(la_arr)

    log.info(f"large activations (up to 10 vals): {la_arr[:10]}")

    # Remove hooks
    for h in hooks:
        h.remove()

    if LOG_MAX_ACTIVATION_INFO:
        model_activation_data.log_activations_maxabs_info()

    activations_data = model_activation_data.get_all_activations_data(
        maxtoken_only=SAVE_MAXTOKEN_DATA_ONLY,
        to_cpu=True,
    )

    return ActivationInfo(
        large_activations=la_arr,
        activation_layers=activations_data,
    )
