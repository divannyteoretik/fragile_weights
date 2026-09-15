import glob

import dotenv
import pandas as pd
import torch
import tqdm

from fragile_weights import RESULTS_DIR
from fragile_weights.act_based import EXPERIMENT_FAMILY, analytics_util
from fragile_weights.act_based.input_tokens_type import InputTokensType
from fragile_weights.act_based.la_dynamics import compute_and_save_la_dynamics
from fragile_weights.act_based.la_hyperparams_grid_search import (
    LAYER_TYPE_ALL,
    LAYER_TYPE_NORMS_ONLY,
    get_gridsearch_dict,
)
from fragile_weights.act_based.la_selection_algorithms import get_topk_activations
from fragile_weights.act_based.w_selection_algorithms import get_zeroing_weights
from fragile_weights.common import util

dotenv.load_dotenv()


def compare_n_samples(df, n_samples_first, n_samples_second):
    # TODO: add algorithm params explicitly, not just as 'algorithm_params' string
    sort_columns = [
        "model",
        "block_selection",
        "la_layer_type",
        "n_samples",
        "get_weights_fn",
        "iteration",
    ]
    n_samples_first = str(n_samples_first)
    n_samples_second = str(n_samples_second)
    df_first = df[df["n_samples"] == n_samples_first].sort_values(by=sort_columns)
    df_second = df[df["n_samples"] == n_samples_second].sort_values(by=sort_columns)

    acc_first = df_first["avg_acc"]
    acc_second = df_second["avg_acc"]

    # mozilla's dataset has 100 samples in total, so comparing
    # with 1000 is meaningless on it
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

    layer_type_dict = {
        "all": LAYER_TYPE_ALL,
        "norms_only": LAYER_TYPE_NORMS_ONLY,
    }

    la_blocks_selection_arr = [0.5]

    input_tokens_type_dict = {
        "bos_eos_r20": InputTokensType.BOS_OR_0,
    }

    config = {
        "model": model_arr,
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
        "n_iterations": [10],
        "n_samples": [10, 25, 50, 100, 1000],
        "la_layer_type": layer_type_dict,
        "input_tokens_type": input_tokens_type_dict,
        "dtype": {"bf16": torch.bfloat16},
        "block_selection": la_blocks_selection_arr,
    }

    res_dir = RESULTS_DIR / EXPERIMENT_FAMILY / "exp_01_choose_sample_size"

    def exp_fn(params):
        return compute_and_save_la_dynamics(params, results_dir=res_dir)

    grid_search_dict = get_gridsearch_dict(config)
    util.grid_search_named(grid_search_dict, util.nothing)
    util.grid_search_named(grid_search_dict, exp_fn)

    experiment_stats_arr = []
    for fname in tqdm.tqdm(glob.glob(f"{res_dir}/*lz4")):
        experiment_data = util.load_lz4_msgpack_obj(fname)
        experiment_stats = analytics_util.get_experiment_stats(experiment_data)
        experiment_stats_arr.extend(experiment_stats)

    df = pd.DataFrame(experiment_stats_arr)
    df = df.convert_dtypes()

    n_samples_pairs = [(i, 1000) for i in (10, 25, 50, 100)]
    for n1, n2 in n_samples_pairs:
        compare_n_samples(df, n1, n2)
