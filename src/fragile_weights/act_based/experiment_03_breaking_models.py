import torch
import util
from input_tokens_type import InputTokensType
from la_dynamics import compute_and_save_la_dynamics
from la_hyperparams_grid_search import (
    LAYER_TYPE_NORMS_ONLY,
    get_zeroing_grid_search_dict,
)
from massive_weights import LALayerType, SimpleBlockSelection

if __name__ == "__main__":
    # 32-40Gb GPU memory
    model_arr = [
        "HuggingFaceTB/SmolLM3-3B-Base",
        "Qwen/Qwen3-8B",
        "Qwen/Qwen3-14B",
        "microsoft/Phi-3-mini-4k-instruct",
        "microsoft/Phi-3-medium-4k-instruct",  # 14B
        # # require license
        "google/gemma-2-9b-it",
        "google/gemma-3-4b-it",
        "google/gemma-3-12b-it",
        "meta-llama/Llama-2-7b-hf",
        "meta-llama/Llama-2-13b-hf",
        "meta-llama/Llama-3.1-8B",
        "mistralai/Mistral-7B-v0.1",
    ]

    # around 90-100Gb GPU memory
    largemodel_arr = [
        "Qwen/Qwen3-32B",
        "openai/gpt-oss-20b",  # we work in fp16, so it might not fit in 40Gb
        # # require license
        "meta-llama/Llama-3.1-70B",
        "mistralai/Mixtral-8x7B-v0.1",
    ]

    # model_arr = largemodel_arr

    model_dict = {m.replace("/", "_"): m for m in model_arr}

    layer_type_dict_linear = {
        "mlpdown_attnoutproj": LALayerType.MLP_DOWN | LALayerType.ATTN_OUT,
    }

    layer_type_dict_linear_and_norms = {
        **layer_type_dict_linear,
        "norms_only": LAYER_TYPE_NORMS_ONLY,
    }

    la_blocks_selection_dict = {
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

    res_dir = "exp_03_breaking_models"

    def exp_fn(params):
        return compute_and_save_la_dynamics(
            params, results_dir=res_dir, skip_repeated_experiments=False
        )

    zeroing_grid_search_dict = get_zeroing_grid_search_dict(config_linear_and_norms)
    util.grid_search_named(zeroing_grid_search_dict, util.nothing)
    util.grid_search_named(zeroing_grid_search_dict, exp_fn)
