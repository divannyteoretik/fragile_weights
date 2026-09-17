import argparse
import subprocess

from fragile_weights import RESULTS_DIR
from fragile_weights.act_based import EXPERIMENT_FAMILY
from fragile_weights.act_based.core import LALayerType
from fragile_weights.act_based.input_tokens_type import InputTokensType
from fragile_weights.act_based.la_dynamics import compute_and_save_la_dynamics
from fragile_weights.act_based.la_hyperparams_grid_search import (
    LAYER_TYPE_NORMS_ONLY,
    get_gridsearch_dict,
)
from fragile_weights.act_based.la_selection_algorithms import get_topk_activations
from fragile_weights.act_based.w_selection_algorithms import get_zeroing_weights
from fragile_weights.common import util

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--device-map", choices=["cuda", "auto", "cpu", "mps"], default="auto"
    )
    parser.add_argument(
        "--dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16"
    )
    args = parser.parse_args()

    model_arr = [
        "gpt2",
        "HuggingFaceTB/SmolLM2-135M",
        # "meta-llama/llama-2-7b-hf",
        # "meta-llama/llama-2-13b-hf",
        # "meta-llama/llama-3-8B",
        # # "meta-llama/llama-3-70B",
        # # "meta-llama/llama-3.1-405B",
        # "Mistral/Mistral-7B-v0.1",
        # "microsoft/phi-3-mini-4k-instruct",
        # # "Mistral/Mixtral-8x7B-v0.1",
        # "microsoft/phi-3-medium-16k-instruct",
        # "google/gemma-2-2b",
        # "google/gemma-2-9b",
        # "google/gemma-2-27b",
    ]

    layer_type_dict_linear = {
        "mlpdown_attnoutproj": LALayerType.MLP_DOWN | LALayerType.ATTN_OUT,
    }

    layer_type_dict_linear_and_norms = {
        # **layer_type_dict_linear,
        "norms_only": LAYER_TYPE_NORMS_ONLY,
    }

    input_tokens_type_dict = {
        "bos": InputTokensType.BOS_OR_0,
    }

    config_base = {
        "model": model_arr,
        "n_iterations": [10],
        "n_samples": [25],
        "la_layer_type": layer_type_dict_linear_and_norms,
        "block_selection": ["all"],
        "get_activations_fn": {"topk_la": get_topk_activations},
        "get_weights_fn": {"zeroing_la": get_zeroing_weights},
        "input_tokens_type": input_tokens_type_dict,
        "maxtoken_only": [True],
        "topk_k_per_iter": [1],
        "get_biases": [False],  # remove the same amount of weights on nets w/wo biases
        "device_map": [args.device_map],
        "dtype": [args.dtype],
    }

    config_linear = {
        **config_base,
        "la_layer_type": layer_type_dict_linear,
    }
    config_linear_and_norms = {
        **config_base,
        "la_layer_type": layer_type_dict_linear_and_norms,
    }

    res_dir = RESULTS_DIR / EXPERIMENT_FAMILY / "exp_03_breaking_models"

    def exp_fn(params):
        result_fname = compute_and_save_la_dynamics(
            params, results_dir=res_dir, skip_repeated_experiments=True
        )

        if result_fname is None:
            return

        seed_arr = [str(seed) for seed in range(2)]
        for rand_x in [1, 2]:
            subprocess.run(
                [
                    "uv",
                    "run",
                    "-m",
                    "fragile_weights.act_based.randomize_experiments",
                    str(result_fname),
                    "--randomize-x-factor",
                    str(rand_x),
                    "--device-map",
                    args.device_map,
                    "--dtype",
                    args.dtype,
                    "--seeds",
                ]
                + seed_arr,
                check=True,
            )

    zeroing_grid_search_dict = get_gridsearch_dict(config_linear_and_norms)
    util.grid_search_named(zeroing_grid_search_dict, util.nothing)
    util.grid_search_named(zeroing_grid_search_dict, exp_fn)
