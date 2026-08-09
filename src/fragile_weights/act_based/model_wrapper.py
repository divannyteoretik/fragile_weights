from __future__ import annotations

import copy

import torch
from transformers import AutoModelForCausalLM, Gemma3ForCausalLM

from fragile_weights.act_based.core import LALayerType, WeightInfo
from fragile_weights.common.util import log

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
        # TODO: separate implementation-agnostic layer types
        # (ATTN_something/MLP_something, ...)
        # and implementation-specific layer types (Linear, LayerNorm,
        # GptOssExperts, ...)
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

DEFAULT_TOKENDIM_MAP = {m: 1 for m in REVERSE_LAYER_MAP}
# WHY, google? I understand that it's -2 for all gemma3 layers
# instead of "1 but sometimes it's 0", but it's still doesn't
# look right, given that it's 1 for all other models, including other
# gemma models
DEFAULT_TOKENDIM_MAP["gemma3_text"] = -2

# we take it via EXPERTS_BLOCK_PREFIX.get(model_type, None), so we don't
# need to specify expert blocks on models without experts
EXPERTS_INFO = {"mixtral": {"prefix": "block_sparse_moe.experts", "n_experts": 8}}


# TODO: hook layers via sublayers (not by iterating over blocks)
# so we can hook the first normalization layer that goes before blocks
class ModelWrapper:
    def __init__(
        self, checkpoint, dtype=torch.bfloat16, device_map=None, use_cache=True
    ):
        self.checkpoint = checkpoint
        self.dtype = dtype
        self.device_map = device_map
        self.use_cache = use_cache
        self.reload_model()

        log.info(f"n_blocks: {len(self.blocks)}")

    def reload_model(self):
        self._model_original = self.load_model()
        self.model_type = str(self._model_original.config.model_type)
        self.init_model_info()

    def init_model_info(self):
        model = self._model_original
        log.info(f"model.device: {model.device}")
        log.info(f"Model type: {type(model)}")

        if hasattr(model, "_original_module"):  # Handle device_map="auto"
            log.info("Found _original_module, unwrapping...")
            model = model._model_original

        self.layername_base = ""
        if hasattr(model, "transformer"):  # GPT-2 style
            log.info("Detected GPT-2 style architecture?")
            self.blocks = model.transformer.h
            self.layername_base = "model.transformer.h"
        elif hasattr(model, "model") and hasattr(model.model, "layers"):  # Llama style
            log.info("Detected Llama style architecture")
            self.blocks = model.model.layers
            self.layername_base = "model.model.layers"
        elif hasattr(model, "model") and hasattr(model.model, "decoder"):  # OPT style
            log.info("Detected OPT style architecture")
            self.blocks = model.model.decoder.layers
            self.layername_base = "model.model.decoder"
        else:
            log.info("Model structure:")
            if hasattr(model, "model"):
                log.info("- Has 'model' attribute")
                log.info(f"  - model type: {type(model.model)}")
                # log.info(f"  - model attributes: {dir(model.model)}")
            log.warning("unknown model architecture, skipping layername_base")
            return

        self.model = model
        self.reverse_layer_map = REVERSE_LAYER_MAP[self.model_type]
        self.default_tokendim = DEFAULT_TOKENDIM_MAP[self.model_type]
        self.experts_info = EXPERTS_INFO.get(self.model_type, None)

    # WARNING: I can't make device_map="auto" work (transformers>=4.51.3): the results
    # are different from launch to launch  even with the same seed.
    # Meanwhile I get the same results with a single cpu/gpu
    def load_model(self):
        checkpoint = self.checkpoint
        device_map = self.device_map
        dtype = self.dtype

        if not isinstance(checkpoint, str):
            return checkpoint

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

    def get_layer_by_weightinfo(self, weightinfo: WeightInfo):
        if weightinfo.is_nonblock_weight:
            layer = self.model
        else:
            layer = self.blocks
        attrs = weightinfo.layer_name.split(".")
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
            f"weightinfo_arr (top {n_logged_weights}): "
            f"{weightinfo_arr[:n_logged_weights]}"
        )

        for weightinfo in weightinfo_arr:
            layer = self.get_layer_by_weightinfo(weightinfo)
            log.debug(f"layer {weightinfo.layer_name}: {layer}")
            log.debug(
                f"layer.weight.shape: {layer.weight.shape}; "
                f"weightinfo.idx: {weightinfo.idx}"
            )

            with torch.no_grad():
                # WARNING: if you implement something new,
                # check that the model weight and passed weight values are the same
                # before transformation is applied
                # This condition holds only if we collected WeightInfos automatically
                # (they were not created manually with weight values different from
                # the model ones)
                # and the corresponding weights were not modified after we
                # collected WeightInfos
                # log.info(f"weightinfo: {weightinfo}")
                if weightinfo.type == "weight":
                    _model_weight_value = layer.weight[weightinfo.idx]
                elif weightinfo.type == "bias":
                    _model_weight_value = layer.bias[weightinfo.idx]
                else:
                    raise ValueError(f"Unknown weight type: {weightinfo.type}")

                # _w_descr = (weightinfo.layer_name, weightinfo.idx)
                # log.info(f"{_w_descr}: model wgt value: {_model_weight_value}")
                # log.info(f"{_w_descr}: wgt value:       {weightinfo.weight_value}")
                # log.info(f"{_w_descr}: f(wgt value):    {transform_fn(weightinfo)}")

                if weightinfo.type == "weight":
                    layer.weight[weightinfo.idx] = transform_fn(weightinfo)
                elif weightinfo.type == "bias":
                    layer.bias[weightinfo.idx] = transform_fn(weightinfo)
                else:
                    raise ValueError(f"Unknown weight type: {weightinfo.type}")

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
