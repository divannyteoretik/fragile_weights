import os
import enum
import copy
from itertools import product

from transformers import AutoTokenizer
import torch

from util import log
import util

import dotenv

dotenv.load_dotenv()

from massive_weights import (
    ModelWrapper,
    LALayerType,
    # BlockSelectionType,
    # BlockSelection,
    SimpleLayerSelection,
    # LayersSelection,
)
from w_transform_algorithms import (
    ALGORITHM_ZEROING_TOPK_ACTIVATIONS_WEIGHTS,
    ALGORITHM_REMOVE_ROWS,
    ALGORITHM_TOPK_INFLUENTIAL_WEIGHTS_GLOBAL,
    ALGORITHM_TOPK_INFLUENTIAL_WEIGHTS,
    ALGORITHM_TOPK_MAXINPUT_WEIGHTS,
    ALGORITHM_TOPK_MAXINPUT_WEIGHTS_GLOBAL,
)
from input_tokens_type import InputTokensType, get_input_tokens
from la_dynamics import compute_and_save_la_dynamics

import massive_weights
from eval_util import eval_ppl_and_acc

from global_config import (
    SAVE_LA_INPUTS_AND_WEIGHTS,
    TOPK_ACTIVATIONS_PER_ITER,
    TOPK_MAX_ACTIVATIONS_REMOVED,
    EVAL_ACC,
    EVAL_ACC_TASKS,
    EVAL_PPL_TASKS,
)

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


def get_base_grid_search_dict(config: dict = {}):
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
        # "google/gemma-2b",
        # "google/gemma-2-2b-it",
        "google/gemma-3-1b-it",
        # # "google/gemma-3-1b-pt", # gives nan, see https://huggingface.co/google/gemma-3-1b-pt/discussions/8
        # "google/gemma-3-1b-pt-qat-q4_0-gguf",
    ]

    model_dict = {m.replace("/", "_"): m for m in model_arr}

    if "model" in config:
        model_dict = config["model"]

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
        10,
        25,
        50,
        100,
        1000,
    ]

    if "n_samples" in config:
        n_samples_arr = config["n_samples"]

    layer_type_dict = {
        # "all": LAYER_TYPE_ALL,
        # "attn_out_only": LALayerType.ATTN_OUT,
        # "postattn_norms_only": LALayerType.POST_ATTN_NORM,
        # "input_norms_only": LALayerType.INPUT_NORM,
        # "norms_only": LAYER_TYPE_NORMS_ONLY,
        # "linear_only": LAYER_TYPE_LINEAR_ONLY,
        # "mlp_down_only": LALayerType.MLP_DOWN,
        "mlpdown_attnoutproj": LALayerType.MLP_DOWN | LALayerType.ATTN_OUT,
    }

    if "la_layer_type" in config:
        layer_type_dict = config["la_layer_type"]

    la_blocks_selection_arr = [
        #0.5,
        #"all",
        "swlike_maxlayertype_only"
    ]

    if "la_blocks_selection" in config:
        la_blocks_selection_arr = config["la_blocks_selection"]

    input_tokens_type_dict = {
        "bos": InputTokensType.BOS_OR_0,
        # "bos_bos": InputTokensType.BOS_OR_0_THEN_BOS_OR_0,
        # "bos_eos": InputTokensType.BOS_OR_0_THEN_EOS_OR_0,
        # "bos_eos_r20": InputTokensType.BOS_OR_0_THEN_EOS_OR_0_THEN_RANGE20,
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
        "block_selection": la_blocks_selection_arr,
        "input_tokens_type": input_tokens_type_dict,
        "dtype": dtype_dict,
    }
    return base_grid_search_dict


def get_topkperiter_arr(config: dict = {}):
    topk_k_per_iter_arr = [
        1,
        # 10,
        # 100,
    ]
    if "topk_k_per_iter" in config:
        topk_k_per_iter_arr = config["topk_k_per_iter"]
    return topk_k_per_iter_arr


def get_maxtokenonly_arr(config: dict = {}):
    maxtoken_only_arr = [
        True,
    ]
    if "maxtoken_only" in config:
        maxtoken_only_arr = config["maxtoken_only"]
    return maxtoken_only_arr


# Something like massive weights, but it might not be exactly the same
# Thus, we don't use the same name
def get_remove_rows_grid_search_dict(config: dict = {}):
    topk_k_per_iter_arr = get_topkperiter_arr(config)
    maxtoken_only_arr = get_maxtokenonly_arr(config)

    remove_rows_algorithm_dict = {"remove_rows": ALGORITHM_REMOVE_ROWS}

    remove_rows_algorithm_params_dict = {
        # we don't use a single underscore inside the parameter names
        # and la_per_iter becomes laperiter
        f"laperiter={n_topk}_maxtokenonly={int(maxtoken_only)}": {
            # get topk activations from each layer
            "get_activations_idxs_fn": {
                "n_topk": n_topk,
                "maxtoken_only": maxtoken_only,
            },
            # get topk activations from all the above topk activations
            "process_layer_activations_fn": {
                "n_topk": n_topk,
            },
            # get minimum set of weights to remove to zero out the activations
            "get_weights_fn": {},
        }
        for n_topk, maxtoken_only in product(topk_k_per_iter_arr, maxtoken_only_arr)
    }

    base_grid_search_dict = get_base_grid_search_dict(config)
    remove_rows_grid_search_dict = {
        **base_grid_search_dict,
        "algorithm": remove_rows_algorithm_dict,
        "algorithm_params": remove_rows_algorithm_params_dict,
    }

    return remove_rows_grid_search_dict


# more similar to super weights: choosing individual weights based on topk large activations
def get_topk_weights_grid_search_dict(config: dict = {}):
    n_topk_activations = TOPK_ACTIVATIONS_PER_ITER

    topk_k_per_iter_arr = get_topkperiter_arr(config)
    maxtoken_only_arr = get_maxtokenonly_arr(config)

    topk_weights_algorithm_dict = {
        "topk_global": ALGORITHM_TOPK_INFLUENTIAL_WEIGHTS_GLOBAL,
        "topk": ALGORITHM_TOPK_INFLUENTIAL_WEIGHTS,
        "maxinput": ALGORITHM_TOPK_MAXINPUT_WEIGHTS,
        "maxinput_global": ALGORITHM_TOPK_MAXINPUT_WEIGHTS_GLOBAL,
    }
    if "algorithm" in config:
        topk_weights_algorithm_dict = config["algorithm"]

    # replace n_topk_activations with n_topk to speed up the
    # algorithm on small n_topk_weights values. I'm not sure if it hurts
    # the quality of the results, but usually it works well
    topk_weights_algorithm_params_dict = {
        f"nla={n_topk_activations}_laperiter={n_topk}_maxtokenonly={int(maxtoken_only)}": {
            "get_activations_idxs_fn": {
                "n_topk": n_topk_activations,
                "maxtoken_only": maxtoken_only,
            },
            "process_layer_activations_fn": {
                "n_topk": n_topk_activations,
            },
            "get_weights_fn": {
                "n_topk_weights": n_topk,
            },
        }
        for n_topk, maxtoken_only in product(topk_k_per_iter_arr, maxtoken_only_arr)
    }

    base_grid_search_dict = get_base_grid_search_dict(config)
    topk_weights_grid_search_dict = {
        **base_grid_search_dict,
        "algorithm": topk_weights_algorithm_dict,
        "algorithm_params": topk_weights_algorithm_params_dict,
    }
    return topk_weights_grid_search_dict


# try to remove minimal amount of weight so they become zeroed, based on topk large activations
def get_zeroing_grid_search_dict(config: dict = {}):
    topk_k_per_iter_arr = get_topkperiter_arr(config)
    maxtoken_only_arr = get_maxtokenonly_arr(config)

    get_biases_arr = [
        True,
    ]
    if "get_biases" in config:
        get_biases_arr = config["get_biases"]

    zeroing_algorithm_dict = {
        "zeroing_topk_la": ALGORITHM_ZEROING_TOPK_ACTIVATIONS_WEIGHTS
    }

    zeroing_algorithm_params_dict = {
        # we don't use a single underscore inside the parameter names
        # and la_per_iter becomes laperiter
        f"laperiter={n_topk}_maxtokenonly={int(maxtoken_only)}_biases={int(get_biases)}": {
            # get topk activations from each layer
            "get_activations_idxs_fn": {
                "n_topk": n_topk,
                "maxtoken_only": maxtoken_only,
            },
            # get topk activations from all the above topk activations
            "process_layer_activations_fn": {
                "n_topk": n_topk,
            },
            # get minimum set of weights to remove to zero out the activations
            "get_weights_fn": {
                "get_biases": get_biases,
            },
        }
        for n_topk, maxtoken_only, get_biases in product(
            topk_k_per_iter_arr, maxtoken_only_arr, get_biases_arr
        )
    }

    base_grid_search_dict = get_base_grid_search_dict(config)
    zeroing_grid_search_dict = {
        **base_grid_search_dict,
        "algorithm": zeroing_algorithm_dict,
        "algorithm_params": zeroing_algorithm_params_dict,
    }
    return zeroing_grid_search_dict


if __name__ == "__main__":
    zeroing_grid_search_dict = get_zeroing_grid_search_dict()

    util.grid_search_named(zeroing_grid_search_dict, util.nothing)
    util.grid_search_named(zeroing_grid_search_dict, compute_and_save_la_dynamics)

    # remove_rows_grid_search_dict = get_remove_rows_grid_search_dict()
    # util.grid_search_named(remove_rows_grid_search_dict, util.nothing)
    # util.grid_search_named(remove_rows_grid_search_dict, compute_and_save_la_dynamics)

    # topk_weights_grid_search_dict = get_topk_weights_grid_search_dict()
    # algorithm_dict = {
    #     "topk": ALGORITHM_TOPK_INFLUENTIAL_WEIGHTS,
    # }
    # topk_weights_grid_search_dict["algorithm"] = algorithm_dict
    # util.grid_search_named(topk_weights_grid_search_dict, util.nothing)
    # util.grid_search_named(topk_weights_grid_search_dict, compute_and_save_la_dynamics)
