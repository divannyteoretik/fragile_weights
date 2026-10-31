import argparse
from functools import partial

import dotenv
import numpy as np
import pandas as pd
import torch
import tqdm

from fragile_weights import ASSETS_DIR, RESULTS_DIR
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
from fragile_weights.common.table_output import dataframe_to_latex

dotenv.load_dotenv()


REFERENCE_SAMPLES = 1000
SAMPLE_COUNTS = (10, 25, 50, 100)
RESULTS_SUBDIR = "exp_01_choose_sample_size"

PAIR_SORT_COLUMNS = [
    "model",
    "block_selection",
    "la_layer_type",
    "input_tokens_type",
    "dtype",
    "get_activations_fn",
    "get_activations_fn_params",
    "get_weights_fn",
    "get_weights_fn_params",
    "n_iterations",
    "iteration",
]

TABLE_HEADERS = (
    "Samples",
    "Matched points",
    "MAE (pp)",
    "Max. AE (pp)",
    r"sMAPE (\%)",
    r"$r$",
    r"PPL MdAPE (\%)",
)
TABLE_FORMATTERS = {
    "n_samples": "d",
    "n_points": "d",
    "accuracy_mae_pp": ".2f",
    "accuracy_max_ae_pp": ".2f",
    "accuracy_smape_pct": ".2f",
    "accuracy_correlation": ".3f",
    "ppl_mdape_pct": ".2f",
}


def get_sample_pair(df, first_count, second_count):
    """Return corresponding rows for two evaluation sample counts."""
    sample_counts = pd.to_numeric(df["n_samples"])

    def select(count):
        return (
            df.loc[sample_counts.eq(int(count))]
            .sort_values(PAIR_SORT_COLUMNS)
            .reset_index(drop=True)
        )

    first, second = select(first_count), select(second_count)
    if len(first) != len(second):
        raise ValueError(
            "sample-count comparisons have different numbers of rows: "
            f"{first_count} has {len(first)}, {second_count} has {len(second)}"
        )
    if not first[PAIR_SORT_COLUMNS].equals(second[PAIR_SORT_COLUMNS]):
        raise ValueError(
            "sample-count comparisons do not contain matching experiment points"
        )
    return first, second


def compare_n_samples(df, first_count, second_count):
    first, second = get_sample_pair(df, first_count, second_count)
    print(f"========== {first_count} vs {second_count} samples ==========")
    for label, column in (
        ("accuracy (average)", "avg_acc"),
        ("perplexity (codeparrot)", "ppl_codeparrot"),
        ("perplexity (average; unavailable for 1,000 Mozilla samples)", "avg_ppl"),
    ):
        print(f"{label}:")
        analytics_util.compare_columns(first[column], second[column])
        print("--------------------")


def paired_values(estimate, reference, column, *, positive=False):
    """Return finite paired values, optionally restricted to positive values."""
    values = estimate[column].to_numpy(dtype=float)
    reference_values = reference[column].to_numpy(dtype=float)
    valid = np.isfinite(values) & np.isfinite(reference_values)
    if positive:
        valid &= (values > 0) & (reference_values > 0)
    return values[valid], reference_values[valid]


def make_comparison_table(df, sample_counts, reference_samples=REFERENCE_SAMPLES):
    """Summarize accuracy and perplexity errors relative to a reference size."""
    rows = []
    for sample_count in sample_counts:
        estimate, reference = get_sample_pair(df, sample_count, reference_samples)
        accuracy, reference_accuracy = paired_values(estimate, reference, "avg_acc")
        ppl, reference_ppl = paired_values(
            estimate, reference, "ppl_codeparrot", positive=True
        )
        accuracy_error = np.abs(accuracy - reference_accuracy)
        ppl_percentage_error = np.abs(ppl - reference_ppl) / reference_ppl

        rows.append(
            {
                "n_samples": int(sample_count),
                "n_points": len(accuracy),
                "accuracy_mae_pp": 100 * accuracy_error.mean(),
                "accuracy_max_ae_pp": 100 * accuracy_error.max(),
                "accuracy_smape_pct": 100
                * analytics_util.smape(accuracy, reference_accuracy),
                "accuracy_correlation": np.corrcoef(accuracy, reference_accuracy)[0, 1],
                "ppl_mdape_pct": 100 * np.median(ppl_percentage_error),
            }
        )
    return pd.DataFrame(rows)


def print_latex_table(summary, reference_samples=REFERENCE_SAMPLES):
    """Print a paper-ready LaTeX table of sample-size comparisons."""
    caption = (
        "Agreement between evaluations using fewer examples per task "
        f"and the {reference_samples}-example reference. Accuracy errors are "
        r"reported in percentage points; sMAPE is reported as a percentage. $r$ "
        "is the Pearson correlation. The CodeParrot perplexity column reports "
        "the median absolute percentage error (MdAPE), using the reference "
        "perplexity as the denominator."
    )
    print(
        dataframe_to_latex(
            summary,
            headers=TABLE_HEADERS,
            alignments=["r"] * len(summary.columns),
            formatters=TABLE_FORMATTERS,
            escape_headers=False,
            caption=caption,
            label="tab:choose-evaluation-sample-size",
        )
    )
    print()


def experiment_config():
    return {
        "model": [
            "gpt2",
            "microsoft/Phi-3-mini-4k-instruct",
            "google/gemma-3-1b-it",
        ],
        "get_activations_fn": {"topk_la": get_topk_activations},
        "get_activations_fn_params": {
            "nla=10_maxtokenonly=1": {"n_topk": 10, "maxtoken_only": True}
        },
        "get_weights_fn": {"zeroing_la": get_zeroing_weights},
        "get_weights_fn_params": {"getbiases=1": {"get_biases": True}},
        "n_iterations": [10],
        "n_samples": [*SAMPLE_COUNTS, REFERENCE_SAMPLES],
        "la_layer_type": {
            "all": LAYER_TYPE_ALL,
            "norms_only": LAYER_TYPE_NORMS_ONLY,
        },
        "input_tokens_type": {"bos_eos_r20": InputTokensType.BOS_OR_0},
        "dtype": {"bf16": torch.bfloat16},
        "block_selection": [0.5],
    }


def load_or_run_experiment():
    results_dir = RESULTS_DIR / EXPERIMENT_FAMILY / RESULTS_SUBDIR
    csv_path = ASSETS_DIR / "derived" / "act_based" / "exp_01_choose_sample_size.csv.gz"
    if csv_path.is_file():
        print(f"loading cached experiment results from {csv_path}")
        return pd.read_csv(csv_path, compression="gzip")

    grid = get_gridsearch_dict(experiment_config())
    util.grid_search_named(grid, util.nothing)
    util.grid_search_named(
        grid, partial(compute_and_save_la_dynamics, results_dir=results_dir)
    )

    rows = []
    for path in tqdm.tqdm(results_dir.glob("*lz4")):
        data = util.load_lz4_msgpack_obj(path)
        rows.extend(analytics_util.get_experiment_stats(data))

    results = pd.DataFrame(rows).convert_dtypes()
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(csv_path, compression="gzip", index=False)
    print(f"saved {len(results)} experiment rows to {csv_path}")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--print-latex-tables",
        action="store_true",
        help="print a paper-ready LaTeX sample-size comparison table",
    )
    args = parser.parse_args()
    results = load_or_run_experiment()

    for sample_count in SAMPLE_COUNTS:
        compare_n_samples(results, sample_count, REFERENCE_SAMPLES)

    if args.print_latex_tables:
        summary = make_comparison_table(results, SAMPLE_COUNTS)
        print_latex_table(summary)


if __name__ == "__main__":
    main()
