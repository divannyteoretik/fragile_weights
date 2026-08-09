from itertools import product

import torch

from fragile_weights.act_based.core import LALayerType
from fragile_weights.act_based.input_tokens_type import InputTokensType
from fragile_weights.act_based.la_dynamics import compute_and_save_la_dynamics
from fragile_weights.act_based.la_selection_algorithms import (
    get_topk_activations,
    get_topk_activations_first_large_layer,
    get_topk_activations_first_layer,
)
from fragile_weights.act_based.w_selection_algorithms import (
    get_massive_weights,
    get_topk_influential_weights,
    get_topk_influential_weights_global,
    get_topk_maxinput_weights,
    get_topk_maxinput_weights_global,
    get_zeroing_weights,
)
from fragile_weights.common import util
from fragile_weights.common.util import log

LAYER_TYPE_NORMS_ONLY = (
    LALayerType._UNUSED
    | LALayerType.POST_ATTN_NORM
    | LALayerType.INPUT_NORM
    | LALayerType.PRE_FEEDFORWARD_NORM
    | LALayerType.POST_FEEDFORWARD_NORM
    | LALayerType.K_NORM
    | LALayerType.Q_NORM
)

# WARNING: we remove attn_q and attn_k since they just slowed down
# model breaking in our first experiments. You might want to re-enable them
LAYER_TYPE_LINEAR_ONLY = (
    LALayerType._UNUSED
    | LALayerType.ATTN_OUT
    | LALayerType.ATTN_V
    # | LALayerType.ATTN_Q
    # | LALayerType.ATTN_K
    | LALayerType.MLP_UP
    | LALayerType.MLP_DOWN
    | LALayerType.MLP_GATE
)

LAYER_TYPE_ALL = LAYER_TYPE_NORMS_ONLY | LAYER_TYPE_LINEAR_ONLY


def get_base_grid_search_dict(config: dict | None = None):
    if config is None:
        config = {}
    model_arr = [
        # "openai/gpt-oss-20b",
        # "HuggingFaceTB/SmolLM2-135M",
        # "HuggingFaceTB/SmolLM2-1.7B",
        # "HuggingFaceTB/SmolLM3-3B-Base"
        # "facebook/opt-125m",
        # "facebook/opt-1.3b",
        # "gpt2",
        # "Qwen/Qwen3-0.6B",
        # "Qwen/Qwen3-1.7B",
        # "Qwen/Qwen3-8B",
        # "Qwen/Qwen3-14B",
        # "Qwen/Qwen3-32B",
        # "allenai/OLMo-1B-0724-hf",
        # # "allenai/OLMo-7B-0724-hf",
        # "microsoft/Phi-3-mini-4k-instruct",
        # "microsoft/Phi-3-medium-128k-instruct",
        # # require license
        # "meta-llama/Llama-2-13b-hf",
        # "meta-llama/Llama-2-70b-hf",
        # "meta-llama/Llama-3.1-8B",
        # "meta-llama/Llama-3.1-70B",
        # "meta-llama/Llama-3.2-1B",
        # "meta-llama/Llama-3.2-3B",
        # "meta-llama/Llama-3.2-8B",
        # "meta-llama/Llama-3.2-70B"
        # "meta-llama/Llama-4-Scout-17B-16E",
        # "mistralai/Mistral-7B-v0.1",
        # "mistralai/Mixtral-8x7B-v0.1",
        # "google/gemma-7b",
        "google/gemma-2b",
        "google/gemma-2-2b-it",
        "google/gemma-3-1b-it",
        # # "google/gemma-3-1b-pt", # gives nan, see https://huggingface.co/google/gemma-3-1b-pt/discussions/8
        # "google/gemma-3-1b-pt-qat-q4_0-gguf",
    ]

    if "model" in config:
        log.info(f"config['model']: {config['model']}")
        model_arr = config["model"]

    model_dict = {m[m.rfind("/") + 1 :]: m for m in model_arr}

    log.info(f"model_dict: {model_dict}")

    n_iterations_arr = [
        # 1,
        10,
        # 50,
        # 100,
    ]

    if "n_iterations" in config:
        n_iterations_arr = config["n_iterations"]

    n_samples_arr = [
        # 1,
        # 10,
        25,
        # 50,
        # 100,
        # 1000,
    ]

    if "n_samples" in config:
        n_samples_arr = config["n_samples"]

    layer_type_dict = {
        # "all": LAYER_TYPE_ALL,
        # "attn_out_only": LALayerType.ATTN_OUT,
        # "postattn_norms_only": LALayerType.POST_ATTN_NORM,
        # "input_norms_only": LALayerType.INPUT_NORM,
        "norms_only": LAYER_TYPE_NORMS_ONLY,
        # "linear_only": LAYER_TYPE_LINEAR_ONLY,
        "mlpdown_only": LALayerType.MLP_DOWN,
        "mlpdown_attnoutproj": LALayerType.MLP_DOWN | LALayerType.ATTN_OUT,
    }

    if "la_layer_type" in config:
        layer_type_dict = config["la_layer_type"]

    block_selection_arr = [
        0.3,
        0.5,
        "all",
        # "swlike_maxlayertype_only"
    ]

    if "block_selection" in config:
        block_selection_arr = config["block_selection"]

    input_tokens_type_dict = {
        "bos": InputTokensType.BOS_OR_0,
        # "bos_bos": InputTokensType.BOS_OR_0_THEN_BOS_OR_0,
        # "bos_eos": InputTokensType.BOS_OR_0_THEN_EOS_OR_0,
        "bos_r20_eos": InputTokensType.BOS_OR_0_THEN_RANGE20_THEN_EOS_OR_0,
        # "bos_range20_eos": InputTokensType.BOS_OR_0_THEN_RANGE20_THEN_EOS_OR_0,
    }
    if "input_tokens_type" in config:
        input_tokens_type_dict = config["input_tokens_type"]

    dtype_dict = {
        "bf16": torch.bfloat16,
        # "fp32": torch.float32,
    }

    if "dtype" in config:
        dtype_dict = config["dtype"]

    base_grid_search_dict = {
        "model": model_dict,
        "n_iterations": n_iterations_arr,
        "n_samples": n_samples_arr,
        "la_layer_type": layer_type_dict,
        "block_selection": block_selection_arr,
        "input_tokens_type": input_tokens_type_dict,
        "dtype": dtype_dict,
    }
    return base_grid_search_dict


def get_topkperiter_arr(config: dict | None = None):
    if config is None:
        config = {}
    topk_k_per_iter_arr = [
        # 1,
        10,
        100,
    ]
    if "topk_k_per_iter" in config:
        topk_k_per_iter_arr = config["topk_k_per_iter"]
    return topk_k_per_iter_arr


def get_maxtokenonly_arr(config: dict | None = None):
    if config is None:
        config = {}
    maxtoken_only_arr = [
        True,
    ]
    if "maxtoken_only" in config:
        maxtoken_only_arr = config["maxtoken_only"]
    return maxtoken_only_arr


# try to remove minimal amount of weight so they become zeroed,
# based on topk large activations
def get_gridsearch_dict(config: dict | None = None):
    if config is None:
        config = {}
    topk_k_per_iter_arr = get_topkperiter_arr(config)
    maxtoken_only_arr = get_maxtokenonly_arr(config)

    get_biases_arr = [
        True,
    ]
    if "get_biases" in config:
        get_biases_arr = config["get_biases"]

    laselection_fn_dict = {
        "topk_la": get_topk_activations,
        "topk_la_fst_large": get_topk_activations_first_large_layer,
        "topk_la_fst": get_topk_activations_first_layer,
    }
    if "get_activations_fn" in config:
        laselection_fn_dict = config["get_activations_fn"]

    w_selection_fn_dict = {
        "zeroing_la": get_zeroing_weights,
        "influential": get_topk_influential_weights,
        "influential_global": get_topk_influential_weights_global,
        "maxinput": get_topk_maxinput_weights,
        "maxinput_global": get_topk_maxinput_weights_global,
        "remove_rows": get_massive_weights,
    }
    if "get_weights_fn" in config:
        w_selection_fn_dict = config["get_weights_fn"]

    la_selection_fn_params_dict = {
        f"nla={n_topk}_maxtokenonly={int(maxtoken_only)}": {
            "n_topk": n_topk,
            "maxtoken_only": maxtoken_only,
        }
        for n_topk, maxtoken_only in product(topk_k_per_iter_arr, maxtoken_only_arr)
    }
    if "get_activations_fn_params" in config:
        la_selection_fn_params_dict = config["get_activations_fn_params"]

    w_selection_fn_params_dict = {
        f"getbiases={int(get_biases)}": {
            "get_biases": get_biases,
        }
        for get_biases in get_biases_arr
    }
    if "get_weights_fn_params" in config:
        w_selection_fn_params_dict = config["get_weights_fn_params"]

    base_grid_search_dict = get_base_grid_search_dict(config)
    grid_search_dict = {
        **base_grid_search_dict,
        "get_activations_fn": laselection_fn_dict,
        "get_weights_fn": w_selection_fn_dict,
        "get_activations_fn_params": la_selection_fn_params_dict,
        "get_weights_fn_params": w_selection_fn_params_dict,
        # "algorithm": zeroing_algorithm_dict,
        # "algorithm_params": zeroing_algorithm_params_dict,
    }
    log.info(f"grid_search_dict: {grid_search_dict}")
    return grid_search_dict


if __name__ == "__main__":
    grid_search_dict = get_gridsearch_dict()
    util.grid_search_named(grid_search_dict, util.nothing)
    util.grid_search_named(grid_search_dict, compute_and_save_la_dynamics)
