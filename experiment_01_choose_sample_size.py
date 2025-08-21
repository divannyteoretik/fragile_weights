from la_hyperparams_grid_search import (
    get_zeroing_grid_search_dict,
    LAYER_TYPE_ALL,
    LAYER_TYPE_NORMS_ONLY,
)
from massive_weights import SimpleBlockSelection
from input_tokens_type import InputTokensType
from la_dynamics import compute_and_save_la_dynamics
import torch
import util

if __name__ == "__main__":
    model_arr = [
        "gpt2",
        "microsoft/Phi-3-mini-4k-instruct",
        "google/gemma-3-1b-it",
    ]
    model_dict = {m.replace("/", "_"): m for m in model_arr}

    layer_type_dict = {
        "all": LAYER_TYPE_ALL,
        "norms_only": LAYER_TYPE_NORMS_ONLY,
    }

    la_blocks_selection_dict = {
        "0.5": SimpleBlockSelection(hooked_ratio=0.5),
    }

    input_tokens_type_dict = {
        "bos_eos_r20": InputTokensType.BOS_OR_0_THEN_EOS_OR_0_THEN_RANGE20,
    }

    config = {
        "model": model_dict,
        "n_iterations": [10],
        "n_samples": [10, 25, 50, 100, 1000],
        "la_layer_type": layer_type_dict,
        "block_selection": la_blocks_selection_dict,
        "input_tokens_type": input_tokens_type_dict,
        "dtype": {"bf16": torch.bfloat16},
        "maxtoken_only": [True],
        "topk_k_per_iter": [10],
        "get_biases": [True],
    }

    res_dir = "exp_01_choose_sample_size"
    exp_fn = lambda params: compute_and_save_la_dynamics(params, results_dir=res_dir)
    zeroing_grid_search_dict = get_zeroing_grid_search_dict(config)
    util.grid_search_named(zeroing_grid_search_dict, util.nothing)
    util.grid_search_named(zeroing_grid_search_dict, exp_fn)
