from la_hyperparams_grid_search import (
    get_zeroing_grid_search_dict,
    get_topk_weights_grid_search_dict,
    get_remove_rows_grid_search_dict,
    LAYER_TYPE_ALL,
    LAYER_TYPE_LINEAR_ONLY,
    LAYER_TYPE_NORMS_ONLY,
)
from massive_weights import SimpleBlockSelection
from input_tokens_type import InputTokensType
from la_dynamics import compute_and_save_la_dynamics
from massive_weights import LALayerType
import torch
import pandas as pd
import tqdm
import glob
import util

import analytics_util

if __name__ == "__main__":
    model_arr = [
        "microsoft/Phi-3-medium-128k-instruct",  # 14B
        "google/gemma-2-9b-it",
        "meta-llama/Llama-2-13b-hf",
    ]
    model_dict = {m.replace("/", "_"): m for m in model_arr}

    layer_type_dict_linear = {
        # "all": LAYER_TYPE_ALL,
        "mlpdown_attnoutproj": LALayerType.MLP_DOWN | LALayerType.ATTN_OUT,
        # "linear_only": LAYER_TYPE_LINEAR_ONLY,
        "mlp_down_only": LALayerType.MLP_DOWN,
    }

    layer_type_dict_linear_and_norms = {
        **layer_type_dict_linear,
        "norms_only": LAYER_TYPE_NORMS_ONLY,
    }

    la_blocks_selection_dict = {
        "0.3": SimpleBlockSelection(hooked_ratio=0.5),
        "0.5": SimpleBlockSelection(hooked_ratio=0.5),
        "all": SimpleBlockSelection(hooked_ratio=1.0),
    }

    input_tokens_type_dict = {
        "bos": InputTokensType.BOS_OR_0,
        "bos_eos_r20": InputTokensType.BOS_OR_0_THEN_EOS_OR_0_THEN_RANGE20,
    }

    config_base = {
        "model": model_dict,
        "n_iterations": [10],
        "n_samples": [25],
        "la_layer_type": layer_type_dict_linear_and_norms,
        "la_blocks_selection": la_blocks_selection_dict,
        "input_tokens_type": input_tokens_type_dict,
        "dtype": {"bf16": torch.bfloat16},
        "maxtoken_only": [True],
        "topk_k_per_iter": [10, 100],
        "get_biases": [True],
    }

    config_linear = {
        **config_base,
        "la_layer_type": layer_type_dict_linear,
    }
    config_linear_and_norms = {
        **config_base,
        "la_layer_type": layer_type_dict_linear_and_norms,
    }

    res_dir = "exp_02_grid_search"
    exp_fn = lambda params: compute_and_save_la_dynamics(
        params, results_dir=res_dir, skip_repeated_experiments=False
    )
    zeroing_grid_search_dict = get_zeroing_grid_search_dict(config_linear_and_norms)
    util.grid_search_named(zeroing_grid_search_dict, util.nothing)
    # util.grid_search_named(zeroing_grid_search_dict, exp_fn)

    # it doesn't make sense to run other algorithms on norm layers:
    # other algorithms
    topk_grid_search_dict = get_topk_weights_grid_search_dict(config_linear)
    util.grid_search_named(topk_grid_search_dict, util.nothing)
    # util.grid_search_named(topk_grid_search_dict, exp_fn)

    remove_rows_grid_search_dict = get_remove_rows_grid_search_dict(config_linear)
    util.grid_search_named(remove_rows_grid_search_dict, util.nothing)
    # util.grid_search_named(remove_rows_grid_search_dict, exp_fn)
