from la_hyperparams_grid_search import (
    get_gridsearch_dict,
    LAYER_TYPE_ALL,
    LAYER_TYPE_NORMS_ONLY,
)
from la_selection_algorithms import get_topk_activations
from w_selection_algorithms import get_zeroing_weights
from input_tokens_type import InputTokensType
from la_dynamics import compute_and_save_la_dynamics
import torch
import pandas as pd
import tqdm
import glob
import util

import analytics_util


def compare_n_samples(df, n_samples_first, n_samples_second):
    # TODO: add algorithm params explicitly, not just as 'algorithm_params' string
    sort_columns = [
        "model",
        "block_selection",
        "la_layer_type",
        "n_samples",
        "algorithm_params",
        "iteration",
    ]
    n_samples_first = str(n_samples_first)
    n_samples_second = str(n_samples_second)
    df_first = df[df["n_samples"] == n_samples_first].sort_values(by=sort_columns)
    df_second = df[df["n_samples"] == n_samples_second].sort_values(by=sort_columns)

    acc_first = df_first["avg_acc"]
    acc_second = df_second["avg_acc"]

    # mozilla's dataset has 100 samples in total, so comparing with 1000 is meaningless on it
    ppl_codeparrot_first = df_first["ppl_codeparrot"]
    ppl_codeparrot_second = df_second["ppl_codeparrot"]

    ppl_avg_first = df_first["avg_ppl"]
    ppl_avg_second = df_second["avg_ppl"]

    print(f"========== {n_samples_first} vs {n_samples_second} samples ==========")
    print("accuracy (average):")
    analytics_util.compare_columns(acc_first, acc_second)
    print("--------------------")
    print("perplexity (codeparrot):")
    analytics_util.compare_columns(ppl_codeparrot_first, ppl_codeparrot_second)
    print("--------------------")
    print("perplexity (average, not applicable when comparing with 1000 samples")
    analytics_util.compare_columns(ppl_avg_first, ppl_avg_second)
    print("--------------------")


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

    la_blocks_selection_arr = [0.5]

    input_tokens_type_dict = {
        "bos_eos_r20": InputTokensType.BOS_OR_0_THEN_EOS_OR_0_THEN_RANGE20,
    }

    config = {
        "model": model_dict,
        "get_activations_fn": {
            "topk_la": get_topk_activations,
        },
        "get_activations_fn_params": {
            "nla=10_maxtokenonly=1": {
                "n_topk": 10,
                "maxtoken_only": True,
            },
        },
        "get_weights_fn": {
            "zeroing_la": get_zeroing_weights,
        },
        "get_weights_fn_params": {
            "getbiases=1": {
                "get_biases": True,
            },
        },
        "n_iterations": [2],
        "n_samples": [10, 25, 50, 100, 1000],
        "la_layer_type": layer_type_dict,
        "input_tokens_type": input_tokens_type_dict,
        "dtype": {"bf16": torch.bfloat16},
        "block_selection": la_blocks_selection_arr,
    }

    res_dir = "exp_01_choose_sample_size"
    exp_fn = lambda params: compute_and_save_la_dynamics(params, results_dir=res_dir)
    grid_search_dict = get_gridsearch_dict(config)
    util.grid_search_named(grid_search_dict, util.nothing)
    util.grid_search_named(grid_search_dict, exp_fn)

    experiment_stats_arr = []
    for fname in tqdm.tqdm(glob.glob(f"{res_dir}/*lz4")):
        experiment_data = util.load_experiment_data(fname)
        experiment_stats = analytics_util.get_experiment_stats(experiment_data)
        experiment_stats_arr.extend(experiment_stats)

    df = pd.DataFrame.from_dict(experiment_stats_arr, orient="columns").convert_dtypes()

    n_samples_pairs = [(i, 1000) for i in (10, 25, 50, 100)]
    for n1, n2 in n_samples_pairs:
        compare_n_samples(df, n1, n2)
