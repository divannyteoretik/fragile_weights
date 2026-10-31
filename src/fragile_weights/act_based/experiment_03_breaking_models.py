import argparse
import subprocess

from fragile_weights import RESULTS_DIR
from fragile_weights.act_based import EXPERIMENT_FAMILY
from fragile_weights.act_based.core import LALayerType
from fragile_weights.act_based.input_tokens_type import InputTokensType
from fragile_weights.act_based.la_dynamics import compute_and_save_la_dynamics
from fragile_weights.act_based.la_hyperparams_grid_search import (
    get_gridsearch_dict,
)
from fragile_weights.act_based.la_selection_algorithms import get_topk_activations
from fragile_weights.act_based.w_selection_algorithms import (
    get_massive_weights,
    get_topk_maxinput_weights,
)
from fragile_weights.common import util
from fragile_weights.config.global_config import SaveActivationMode

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--device-map", choices=["cuda", "auto", "cpu", "mps"], default="auto"
    )
    parser.add_argument(
        "--dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16"
    )
    parser.add_argument(
        "--n-random-launches",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--randomize-x-factors",
        type=int,
        nargs="+",
        default=[1, 2],
    )
    args = parser.parse_args()

    model_arr = [
        "meta-llama/llama-2-7b-hf",
        "meta-llama/llama-2-13b-hf",
        "meta-llama/Meta-Llama-3-8B",
        # "meta-llama/llama-3-70B",
        # "meta-llama/llama-3.1-405B",
        "mistralai/Mistral-7B-v0.1",
        "microsoft/phi-3-mini-4k-instruct",
        # # "mistralai/Mixtral-8x7B-v0.1",
        "microsoft/phi-3-medium-4k-instruct",
        "google/gemma-2-2b",
        "google/gemma-2-9b",
        # "google/gemma-2-27b",
    ]

    layer_type_dict_mlpdown = {
        "mlpdown": LALayerType.MLP_DOWN,
    }

    input_tokens_type_dict = {
        "codeparrot_dataset": InputTokensType.CODEPARROT_DATASET,
    }

    config_base = {
        "model": model_arr,
        "n_iterations": [50],
        "n_samples": [25],
        "eval_max_length": [256],
        "la_layer_type": layer_type_dict_mlpdown,
        "block_selection": ["all"],
        "get_activations_fn": {"topk_la": get_topk_activations},
        "input_tokens_type": input_tokens_type_dict,
        "calib_samples": [8],
        "calib_max_length": [255],
        "maxtoken_only": [False],
        "save_activation_mode": {"none": SaveActivationMode.NONE},
        "topk_k_per_iter": [1],
        "device_map": [args.device_map],
        "dtype": [args.dtype],
    }

    massive_weight_inspired_config = {
        **config_base,
        "get_weights_fn": {"mwi": get_massive_weights},
        "get_weights_fn_params": {"none": {}},
    }
    super_weight_inspired_config = {
        **config_base,
        "get_weights_fn": {"swi": get_topk_maxinput_weights},
        "get_weights_fn_params": {
            "ntopkw=1": {"n_topk_weights": 1},
        },
    }

    res_dir = RESULTS_DIR / EXPERIMENT_FAMILY / "exp_03_breaking_models"

    def exp_fn(params):
        result_fname = compute_and_save_la_dynamics(
            params, results_dir=res_dir, skip_repeated_experiments=True
        )

        if result_fname is None:
            return

        seed_arr = [str(seed) for seed in range(args.n_random_launches)]
        if args.n_random_launches > 0:
            for rand_x in args.randomize_x_factors:
                # WARNING: if you ever run the randomization on massive weights,
                # keep in mind that it's full randomization, i.e., we remove
                # N_WEIGHTS_PER_ROW*N_ROWS weights from the parameter randomly
                # instead of removing random N_ROWS rows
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

    for config in (massive_weight_inspired_config, super_weight_inspired_config):
        grid_search_dict = get_gridsearch_dict(config)
        util.grid_search_named(grid_search_dict, util.nothing)
        util.grid_search_named(grid_search_dict, exp_fn)
