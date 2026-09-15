import copy
from typing import Any

import torch

from fragile_weights import RESULTS_DIR
from fragile_weights.act_based import EXPERIMENT_FAMILY
from fragile_weights.act_based.core import LALayerType
from fragile_weights.act_based.la_dynamics import compute_and_save_la_dynamics
from fragile_weights.act_based.la_hyperparams_grid_search import (
    LAYER_TYPE_NORMS_ONLY,
    InputTokensType,
    get_gridsearch_dict,
)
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

DEBUG_MODE = True

if __name__ == "__main__":
    model_arr = [
        "microsoft/Phi-3-medium-4k-instruct",  # 14B
        "google/gemma-2-9b-it",
        "meta-llama/Llama-2-13b-hf",
    ]
    if DEBUG_MODE:
        model_arr = ["HuggingFaceTB/SmolLM2-135M"]

    n_topk_arr = [10, 100]
    if DEBUG_MODE:
        n_topk_arr = [1]

    la_selection_params = {
        f"nla={n_topk}_maxtokenonly=1": {
            "n_topk": n_topk,
            "maxtoken_only": True,
        }
        for n_topk in n_topk_arr
    }
    # remove largest activations on the same layer where we found them
    # here we experiment with different block selections
    inplace_block_selection_arr = [0.3, 0.5, "all"]
    if DEBUG_MODE:
        inplace_block_selection_arr = [0.3]
    inplace_config = {
        "block_selection": inplace_block_selection_arr,
        "get_activations_fn": {
            "topk": get_topk_activations,
        },
        "get_activations_fn_params": la_selection_params,
    }
    # find largest activation and remove activation with the same index
    # from an earlier block (e.g., from the first block)
    earlier_block_config = {
        "block_selection": ["all"],
        "get_activations_fn": {
            "topkfstlarge": get_topk_activations_first_large_layer,
            "topkfstlr": get_topk_activations_first_layer,
        },
        "get_activations_fn_params": la_selection_params,
    }

    # on all algorithms except zeroing
    linear_layer_arr = {
        "mlpdown_attnoutproj": LALayerType.MLP_DOWN | LALayerType.ATTN_OUT,
        "mlpdown_only": LALayerType.MLP_DOWN,
    }

    if DEBUG_MODE:
        linear_layer_arr = {
            "mlpdownonly": LALayerType.MLP_DOWN,
        }

    linear_layer_config_topkw: dict[str, Any] = {
        # we always select 100 large activations
        # and then choose 10 or 100 weights from based on those activations
        # We might have different results with different number of
        # activations in some algorithms (e.g., influential), but we don't check
        # it here, and leave top_k_weights as a parameter.
        "get_activations_fn_params": {
            "nla=100_maxtokenonly=1": {
                "n_topk": 100,
                "maxtoken_only": True,
            }
        },
        "get_weights_fn": {
            "influential": get_topk_influential_weights,
            "influential_global": get_topk_influential_weights_global,
            "maxinput": get_topk_maxinput_weights,
            "maxinput_global": get_topk_maxinput_weights_global,
        },
        "get_weights_fn_params": {
            f"ntopkw={n_topk}": {
                "n_topk_weights": n_topk,
            }
            for n_topk in n_topk_arr
        },
        "la_layer_type": linear_layer_arr,
    }

    linear_layer_config_remove_rows = copy.deepcopy(linear_layer_config_topkw)
    linear_layer_config_remove_rows["get_weights_fn"] = {
        "remove_rows": get_massive_weights,
    }
    linear_layer_config_remove_rows["get_weights_fn_params"] = {"no": {}}
    linear_layer_config_remove_rows["get_activations_fn_params"] = la_selection_params

    # we process norms with zeroing, but we can use any other algorithm
    # (at least in theory) because we always have a single parameter for
    # a given activation value (one weight)
    # and it doesn't matter how we select weights to remove
    zeroing_config = {
        "get_weights_fn": {
            "zeroing_la": get_zeroing_weights,
        },
        "get_weights_fn_params": {
            "getbiases=1": {
                "get_biases": True,
            },
        },
        "la_layer_type": {
            "norms_only": LAYER_TYPE_NORMS_ONLY,
            **linear_layer_arr,
        },
    }

    n_iterations_arr = [10]
    if DEBUG_MODE:
        n_iterations_arr = [5]

    n_samples_arr = [25]
    if DEBUG_MODE:
        n_samples_arr = [20]

    input_tokens_type_dict = {
        "bos": InputTokensType.BOS_OR_0,
        "bos_r20_eos": InputTokensType.BOS_OR_0_THEN_RANGE20_THEN_EOS_OR_0,
    }
    if DEBUG_MODE:
        input_tokens_type_dict = {
            # "codeparrot": InputTokensType.CODEPARROT_DATASET,
            "bos": InputTokensType.BOS_OR_0,
        }

    base_config = {
        "model": model_arr,
        "maxtoken_only": [True],
        "n_iterations": n_iterations_arr,
        "n_samples": n_samples_arr,
        "dtype": {"bf16": torch.bfloat16},
        "input_tokens_type": input_tokens_type_dict,
    }

    res_dir = RESULTS_DIR / EXPERIMENT_FAMILY / "exp_02_grid_search"

    def exp_fn(params):
        return compute_and_save_la_dynamics(params, results_dir=res_dir)

    n_experiments_total = 0
    for layer_selection_config in [inplace_config, earlier_block_config]:
        for w_selection_config in [
            # linear_layer_config_topkw,
            # linear_layer_config_remove_rows,
            zeroing_config,
        ]:
            log.info(f"layer_selection_config: {layer_selection_config}")
            log.info(f"w_selection_config: {w_selection_config}")

            config = {
                **base_config,
                **layer_selection_config,
                **w_selection_config,
            }
            grid_search_dict = get_gridsearch_dict(config=config)
            n_experiments_total += util.grid_search_named(
                grid_search_dict, util.nothing
            )
            util.grid_search_named(grid_search_dict, exp_fn)

    log.info(f"n_experiments_total: {n_experiments_total}")
