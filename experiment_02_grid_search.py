import torch

import util

from la_hyperparams_grid_search import LAYER_TYPE_NORMS_ONLY, get_gridsearch_dict

from massive_weights import LALayerType
from la_selection_algorithms import (
    get_topk_activations,
    get_topk_activations_first_large_layer,
    get_topk_activations_first_layer,
)
from w_selection_algorithms import (
    get_zeroing_weights,
    get_topk_influential_weights,
    get_topk_influential_weights_global,
    get_topk_maxinput_weights,
    get_topk_maxinput_weights_global,
    get_massive_weights,
)

from la_dynamics import compute_and_save_la_dynamics

if __name__ == "__main__":
    model_arr = [
        "microsoft/Phi-3-medium-128k-instruct",  # 14B
        "google/gemma-2-9b-it",
        "meta-llama/Llama-2-13b-hf",
    ]

    # remove largest activations on the same layer where we found them
    # here we experiment with different block selections
    inplace_config = {
        "block_selection": [0.3, 0.5, "all"],
        "get_activations_fn": {
            "topk": get_topk_activations,
        },
    }
    # find largest activation and remove activation with the same index
    # from an earlier block (e.g., from the first block)
    earlier_block_config = {
        "block_selection": ["all"],
        "get_activations_fn": {
            "topk_fst_large_lr": get_topk_activations_first_large_layer,
            "topk_fst_lr": get_topk_activations_first_layer,
        },
    }

    # on all algorithms except zeroing
    linear_layers = {
        "mlpdown_attnoutproj": LALayerType.MLP_DOWN | LALayerType.ATTN_OUT,
        "mlpdown_only": LALayerType.MLP_DOWN,
    }
    linear_layer_config = {
        "get_weights_fn": {
            "influential": get_topk_influential_weights,
            "influential_global": get_topk_influential_weights_global,
            "maxinput": get_topk_maxinput_weights,
            "maxinput_global": get_topk_maxinput_weights_global,
            "remove_rows": get_massive_weights,
        },
        "la_layer_type": {
            "mlpdown_attnoutproj": LALayerType.MLP_DOWN | LALayerType.ATTN_OUT,
            "mlpdown_only": LALayerType.MLP_DOWN,
        },
    }

    # only on zeroing algorithm
    linear_and_norms_layer_config = {
        "get_weights_fn": {
            "zeroing_la": get_zeroing_weights,
        },
        "la_layer_type": {
            "norms_only": LAYER_TYPE_NORMS_ONLY,
            **linear_layers,
        },
    }

    base_config = {
        "model": model_arr,
        "topk_k_per_iter": [10, 100],
        "maxtoken_only": [True],
        "n_iterations": [10],
        "n_samples": [25],
        "dtype": {"bf16": torch.bfloat16},
        "get_biases": [True],
    }

    for layer_selection_config in [inplace_config, earlier_block_config]:
        for layer_type_config in [linear_layer_config, linear_and_norms_layer_config]:
            config = {
                **base_config,
                **layer_selection_config,
                **layer_type_config,
            }
            grid_search_dict = get_gridsearch_dict(config=config)
            util.grid_search_named(grid_search_dict, util.nothing)
            util.grid_search_named(grid_search_dict, compute_and_save_la_dynamics)
