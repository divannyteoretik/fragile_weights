#!/usr/bin/env python3
"""Print aggregate maximum-activation results from dense-mask experiments.

The aggregate summaries are printed first, followed by the full per-model
tables. Output is Markdown by default; pass ``--print-latex-tables`` for LaTeX.
MNIST results are read from the ``mnist`` subdirectory of ``--results-dir`` and
training seeds are grouped by default. ``--relative`` divides activations by
each launch's iteration-zero value.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fragile_weights.common.table_output import dataframe_to_latex, latex_escape

from scripts.result_tables import (
    build_gradient_result_table,
    load_or_build_gradient_result_table,
)
from scripts.table_output import render_markdown_table

SCORES = ("abs_grad_x_w", "neg_grad_x_w", "abs_w")
COMPARISON_SCORES = ("abs_w", "abs_grad_x_w", "neg_grad_x_w")
VARIANTS = ("baseline", "usual", "random", "inverse", "random_inverse")

MODEL_ORDER = {"llm": 0, "resnet": 1, "vit": 2}
DEFAULT_CACHE = Path("assets/derived/grad_based/dense_masks.csv.gz")


def load_results(
    results_dir: Path,
    *,
    cache: Path | None = DEFAULT_CACHE,
    rebuild_cache: bool = False,
    workers: int | None = None,
) -> pd.DataFrame:
    """Load root and ``mnist/`` launches and select activation observations."""
    mnist_results_dir = results_dir / "mnist"
    paths = sorted(
        (*results_dir.glob("*.json"), *results_dir.glob("*.json.zst"))
    ) + sorted(
        (*mnist_results_dir.glob("*.json"), *mnist_results_dir.glob("*.json.zst"))
    )
    if cache is None and not paths:
        raise FileNotFoundError(
            f"no JSON results found in {results_dir} or {mnist_results_dir}"
        )
    if rebuild_cache and not paths:
        raise FileNotFoundError("--rebuild-cache requires raw dense-mask results")

    iterations = (
        build_gradient_result_table(paths, workers=workers)
        if cache is None
        else load_or_build_gradient_result_table(
            paths, cache, rebuild=rebuild_cache, workers=workers
        )
    )
    iterations = iterations.assign(
        path=iterations["source_path"],
        score=iterations["config.score"],
        parameter_filter=iterations["config.filter"],
        variant=iterations.get(
            "config.mask_variant",
            pd.Series("usual", index=iterations.index),
        ).fillna("usual"),
        dense_fraction=iterations["config.dense_fraction_per_iter"],
    )
    eligible = iterations.loc[
        iterations["score"].isin(SCORES)
        & iterations["variant"].isin(VARIANTS[1:])
        & iterations["dense_fraction"].gt(0)
    ].copy()
    baselines = (
        eligible.loc[eligible["iteration"].eq(0)]
        .groupby("path", sort=False)["max_activation"]
        .first()
    )
    eligible["baseline_activation"] = eligible["path"].map(baselines)
    final = (
        eligible.sort_values("iteration")
        .groupby("path", as_index=False, sort=False)
        .tail(1)
    )
    # Only primary launches contribute a baseline; otherwise every control
    # launch would duplicate it.
    baseline = eligible.loc[
        eligible["variant"].eq("usual") & eligible["iteration"].eq(0)
    ].copy()
    baseline["variant"] = "baseline"

    return (
        pd.concat([final, baseline], ignore_index=True)
        .rename(
            columns={
                "dense_fraction": "fraction",
                "max_activation": "activation",
            }
        )
        .dropna(subset=["activation"])
    )


def make_relative(results: pd.DataFrame) -> pd.DataFrame:
    """Divide each launch's activations by its iteration-zero activation."""
    missing = results.loc[results["baseline_activation"].isna(), "path"].unique()
    if len(missing):
        paths = sorted(map(str, missing))
        raise ValueError(f"result files have no iteration-zero activation: {paths}")
    zero = results.loc[results["baseline_activation"].eq(0), "path"].unique()
    if len(zero):
        raise ValueError(
            "cannot compute relative activations with a zero iteration-zero value: "
            f"{sorted(map(str, zero))}"
        )

    relative = results.copy()
    relative["activation"] = (
        relative["activation"] / relative["baseline_activation"]
    )
    return relative


def non_mnist_label(model: str, model_type: str) -> str:
    """Use the exact checkpoint basename, preserving its official casing."""
    del model_type
    return Path(model).name


MNIST_MODEL_PATTERN = re.compile(
    r"optimizer_([^_/]+)__lr_([^_/]+)__seed_([^/]+)/"
    r"(?:accuracy_([0-9.]+)|(final))\.pt$"
)


def group_mnist_results_by_seed(results: pd.DataFrame) -> pd.DataFrame:
    """Combine checkpoints that differ only by their training seed."""
    results = results.copy()
    is_mnist = results["model_type"].eq("mnistmlp")
    results.loc[is_mnist, "model"] = results.loc[is_mnist, "model"].str.replace(
        r"__seed_\d+/", "__seed_all/", regex=True
    )
    return results


def mnist_label(model: str) -> str:
    """Describe a checkpoint by its training parameters."""
    match = MNIST_MODEL_PATTERN.search(model)
    if not match:
        return Path(model).name
    optimizer, lr, seed, accuracy, final = match.groups()
    accuracy_label = "final" if final else f"{float(accuracy):g}"
    seed_label = "" if seed == "all" else f", seed={seed}"
    return (
        f"{optimizer.capitalize()}, lr={float(lr):g}, "
        f"acc={accuracy_label}{seed_label}"
    )


def model_sort_key(model: str, model_type: str, *, is_mnist: bool) -> Any:
    if not is_mnist:
        return MODEL_ORDER.get(model_type, 99), model
    match = MNIST_MODEL_PATTERN.search(model)
    if not match:
        return (model,)
    optimizer, lr, seed, accuracy, final = match.groups()
    del final
    seed_order = -1 if seed == "all" else int(seed)
    accuracy_order = float("inf") if accuracy is None else float(accuracy)
    return optimizer.lower(), float(lr), accuracy_order, seed_order


def format_activation(value: float) -> str:
    """Format an activation compactly while retaining useful precision."""
    magnitude = abs(value)
    if magnitude >= 1_000:
        return f"{value:,.0f}".replace(",", "\N{NARROW NO-BREAK SPACE}")
    if magnitude >= 100:
        return f"{value:.1f}".rstrip("0").rstrip(".")
    if magnitude >= 10:
        return f"{value:.2f}".rstrip("0").rstrip(".")
    return f"{value:.3g}"


def summarize_variant(values: pd.Series, *, include_range: bool) -> str:
    """Format a median, optionally followed by the observed min--max range."""
    numeric = values.astype(float).to_numpy()
    if numeric.size == 0:
        return "--"
    median = format_activation(float(np.median(numeric)))
    if not include_range:
        return median
    minimum_value = float(numeric.min())
    maximum_value = float(numeric.max())
    if minimum_value == maximum_value:
        return median
    minimum = format_activation(minimum_value)
    maximum = format_activation(maximum_value)
    return f"{median} [{minimum}--{maximum}]"


def score_label(score: str) -> str:
    if score == "abs_grad_x_w":
        return r"$|grad\cdot w|$"
    if score == "neg_grad_x_w":
        return r"$-grad\cdot w$"
    if score == "abs_w":
        return r"$|w|$"
    return latex_escape(score)


def table_rows(
    results: pd.DataFrame,
    *,
    score: str,
    fraction: float,
    is_mnist: bool,
    latex: bool,
) -> list[list[str]]:
    """Build display-ready rows in a stable model order."""
    population_mask = results["model_type"].eq("mnistmlp")
    subset = results.loc[
        (population_mask == is_mnist)
        & results["score"].eq(score)
        & results["fraction"].eq(fraction)
    ]
    if subset.empty:
        return []

    model_types = subset.drop_duplicates("model").set_index("model")["model_type"]
    models = sorted(
        subset["model"].unique(),
        key=lambda model: model_sort_key(
            model, model_types[model], is_mnist=is_mnist
        ),
    )
    rows: list[list[str]] = []
    for model in models:
        model_results = subset.loc[subset["model"].eq(model)]
        label = (
            mnist_label(model)
            if is_mnist
            else non_mnist_label(model, model_types[model])
        )
        variant_values = {
            variant: model_results.loc[
                model_results["variant"].eq(variant), "activation"
            ]
            for variant in VARIANTS
        }
        row = [
            label,
            *(
                summarize_variant(values, include_range=len(values) > 1)
                for values in variant_values.values()
            ),
        ]

        def median(variant: str) -> float | None:
            values = variant_values[variant]
            if values.empty:
                return None
            return float(np.median(values.astype(float).to_numpy()))

        usual = median("usual")
        random = median("random")
        inverse = median("inverse")
        random_inverse = median("random_inverse")
        exception_indices: list[int] = []
        if usual is not None and random is not None and usual >= random:
            exception_indices.append(2)
        if (
            inverse is not None
            and random_inverse is not None
            and inverse <= random_inverse
        ):
            exception_indices.append(4)
        for index in exception_indices:
            row[index] = (
                rf"\textbf{{{row[index]}}}" if latex else f"**{row[index]}**"
            )
        rows.append(row)
    return rows


def aggregate_rows(
    results: pd.DataFrame,
    *,
    is_mnist: bool,
    ratio_statistic: str,
) -> list[list[str]]:
    """Summarize target--random comparisons over model-level medians."""
    if ratio_statistic not in {"mean", "median"}:
        raise ValueError(f"unknown ratio statistic: {ratio_statistic!r}")
    population_mask = results["model_type"].eq("mnistmlp")
    subset = results.loc[population_mask == is_mnist]
    rows: list[list[str]] = []
    for score in COMPARISON_SCORES:
        score_results = subset.loc[subset["score"].eq(score)]
        for fraction in sorted(score_results["fraction"].unique()):
            fraction_results = score_results.loc[
                score_results["fraction"].eq(fraction)
            ]
            model_variant_medians = fraction_results.groupby(
                ["model", "variant"], sort=False
            )["activation"].median().unstack()

            def comparison(
                target: str, random: str, *, target_is_lower: bool
            ) -> tuple[str, str]:
                if (
                    target not in model_variant_medians
                    or random not in model_variant_medians
                ):
                    return "0/0", "--"
                paired = model_variant_medians[[target, random]].dropna()
                paired = paired.loc[paired[random].ne(0)]
                ratios = paired[target] / paired[random]
                successes = ratios.lt(1) if target_is_lower else ratios.gt(1)
                count = f"{int(successes.sum())}/{len(ratios)}"
                aggregate = (
                    ratios.mean()
                    if ratio_statistic == "mean"
                    else ratios.median()
                )
                ratio = (
                    "--"
                    if ratios.empty
                    else format_activation(float(aggregate))
                )
                return count, ratio

            removal_count, removal_ratio = comparison(
                "usual", "random", target_is_lower=True
            )
            retention_count, retention_ratio = comparison(
                "inverse", "random_inverse", target_is_lower=False
            )
            rows.append(
                [
                    score_label(score),
                    f"{100 * float(fraction):g}%",
                    removal_count,
                    removal_ratio,
                    retention_count,
                    retention_ratio,
                ]
            )
    return rows


def score_comparison_rows(
    results: pd.DataFrame,
    *,
    fraction: float,
    is_mnist: bool,
) -> list[list[str]]:
    """Compare target removal and retention across scoring functions."""
    population_mask = results["model_type"].eq("mnistmlp")
    subset = results.loc[
        (population_mask == is_mnist)
        & results["score"].isin(COMPARISON_SCORES)
        & results["fraction"].eq(fraction)
    ]
    if subset.empty:
        return []

    model_types = subset.drop_duplicates("model").set_index("model")["model_type"]
    models = sorted(
        subset["model"].unique(),
        key=lambda model: model_sort_key(
            model, model_types[model], is_mnist=is_mnist
        ),
    )
    rows: list[list[str]] = []
    for model in models:
        model_results = subset.loc[subset["model"].eq(model)]
        label = (
            mnist_label(model)
            if is_mnist
            else non_mnist_label(model, model_types[model])
        )
        baseline_candidates = [
            model_results.loc[
                model_results["score"].eq(score)
                & model_results["variant"].eq("baseline"),
                "activation",
            ]
            for score in COMPARISON_SCORES
        ]
        initial_values = max(baseline_candidates, key=len)
        cells = [
            model_results.loc[
                model_results["score"].eq(score)
                & model_results["variant"].eq(variant),
                "activation",
            ]
            for variant in ("usual", "inverse")
            for score in COMPARISON_SCORES
        ]
        rows.append(
            [
                label,
                summarize_variant(
                    initial_values, include_range=len(initial_values) > 1
                ),
                *(
                    summarize_variant(values, include_range=len(values) > 1)
                    for values in cells
                ),
            ]
        )
    return rows


TABLE_HEADERS = (
    "Model",
    "Baseline",
    "Top removed",
    "Random removed",
    "Top retained",
    "Random retained",
)


def print_markdown_table(
    rows: list[list[str]],
    *,
    score: str,
    fraction: float,
    is_mnist: bool,
    relative: bool,
) -> None:
    metric = (
        "Relative maximum activations" if relative else "Maximum activations"
    )
    population_suffix = " (MNIST models)" if is_mnist else ""
    print(
        f"\n### {metric} for the {score_label(score)} selection with a "
        f"{100 * fraction:g}% top-score mask{population_suffix}\n"
    )
    print(
        "Random controls are matched per parameter tensor; for each seed, "
        "Random retained is the complement of Random removed. Exceptions "
        "to the predominant target--random relationship are highlighted in "
        "bold. Specifically, bold marks a target removal that is not below the "
        "random median or a target retention that is not above the random "
        "median.\n"
    )
    headers = ("Parameters", *TABLE_HEADERS[1:]) if is_mnist else TABLE_HEADERS
    print(
        render_markdown_table(
            headers,
            rows,
            alignments=["left", *("right" for _ in headers[1:])],
        )
    )


def print_latex_table(
    rows: list[list[str]],
    *,
    score: str,
    fraction: float,
    is_mnist: bool,
    relative: bool,
) -> None:
    metric = "Relative maximum activations" if relative else "Maximum activations"
    population_suffix = " for MNIST models" if is_mnist else ""
    fraction_label = f"{100 * fraction:g}".replace(".", "p")
    population_label = "mnist" if is_mnist else "non-mnist"
    caption = (
        f"{metric} for the {score_label(score)} selection with a "
        f"{100 * fraction:g}\\% top-score mask{population_suffix}. "
        "Random controls are matched per parameter tensor; for each seed, "
        "Random retained is the complement of Random removed. Repeated "
        "observations are reported as median [minimum--maximum]; when all "
        "observations are equal, only the single value is shown. Bold marks a "
        "target removal that is not below the random median or a target "
        "retention that is not above the random median."
    )
    headers = ("Parameters", *TABLE_HEADERS[1:]) if is_mnist else TABLE_HEADERS
    table = pd.DataFrame(rows, columns=headers)
    for column in headers[1:]:
        table[column] = table[column].str.replace(
            "\N{NARROW NO-BREAK SPACE}", r"\,", regex=False
        )
    print(
        dataframe_to_latex(
            table,
            alignments=["l", *("r" for _ in headers[1:])],
            raw_columns=headers[1:],
            caption=caption,
            label=f"tab:dense-mask-{population_label}-{score}-{fraction_label}",
        )
    )
    print()


def score_comparison_headers(*, is_mnist: bool) -> tuple[str, ...]:
    first = "Parameters" if is_mnist else "Model"
    return (
        first,
        "Initial",
        *(
            f"Target removed {score_label(score)}"
            for score in COMPARISON_SCORES
        ),
        *(
            f"Target retained {score_label(score)}"
            for score in COMPARISON_SCORES
        ),
    )


def print_score_comparison_table(
    rows: list[list[str]],
    *,
    fraction: float,
    is_mnist: bool,
    relative: bool,
    latex: bool,
) -> None:
    metric = "Relative maximum activations" if relative else "Maximum activations"
    population_suffix = " for MNIST models" if is_mnist else ""
    headers = score_comparison_headers(is_mnist=is_mnist)
    if not latex:
        print(
            f"\n### {metric}: score comparison with a "
            f"{100 * fraction:g}% top-score mask{population_suffix}\n"
        )
        print(
            render_markdown_table(
                headers,
                rows,
                alignments=["left", *("right" for _ in headers[1:])],
            )
        )
        return

    fraction_label = f"{100 * fraction:g}".replace(".", "p")
    population_label = "mnist" if is_mnist else "non-mnist"
    table = pd.DataFrame(rows, columns=headers)
    for column in headers[1:]:
        table[column] = table[column].str.replace(
            "\N{NARROW NO-BREAK SPACE}", r"\,", regex=False
        )
    caption = (
        f"{metric} after removing or retaining the target parameters selected "
        f"by each score with a {100 * fraction:g}\\% top-score mask"
        f"{population_suffix}. Repeated observations are reported as median "
        "[minimum--maximum]; when all observations are equal, only the single "
        "value is shown."
    )
    print(
        dataframe_to_latex(
            table,
            alignments=["l", *("r" for _ in headers[1:])],
            raw_columns=headers[1:],
            escape_headers=False,
            caption=caption,
            label=(
                f"tab:dense-mask-score-comparison-{population_label}-"
                f"{fraction_label}"
            ),
        )
    )
    print()


def summary_headers(ratio_statistic: str) -> tuple[str, ...]:
    statistic = ratio_statistic.capitalize()
    return (
        "Score",
        "Mask",
        "Removal: target $<$ random",
        f"{statistic} removal target / random",
        "Retention: target $>$ random",
        f"{statistic} retention target / random",
    )


def print_aggregate_table(
    rows: list[list[str]],
    *,
    is_mnist: bool,
    latex: bool,
    ratio_statistic: str,
) -> None:
    """Print one compact target--random summary for a model population."""
    population = "MNIST configurations" if is_mnist else "non-MNIST models"
    headers = summary_headers(ratio_statistic)
    statistic = "arithmetic mean" if ratio_statistic == "mean" else "median"
    explanation = (
        "Each model is represented by the median over repeated observations. "
        f"Counts and {statistic} ratios include only models with both target "
        "and random results; denominators therefore show the available coverage."
    )
    if not latex:
        print(f"\n### Dense-mask target--random summary ({population})\n")
        print(explanation + "\n")
        print(
            render_markdown_table(
                headers,
                rows,
                alignments=["left", *("right" for _ in headers[1:])],
            )
        )
        return

    table = pd.DataFrame(rows, columns=headers)
    table["Mask"] = table["Mask"].str.replace("%", r"\%", regex=False)
    for column in headers[1:]:
        table[column] = table[column].str.replace(
            "\N{NARROW NO-BREAK SPACE}", r"\,", regex=False
        )
    print(
        dataframe_to_latex(
            table,
            alignments=["l", *("r" for _ in headers[1:])],
            raw_columns=headers,
            escape_headers=False,
            caption=(
                f"Aggregate fixed-fraction activation results for {population}. "
                f"{explanation} Full per-model results are printed below and "
                "are also available in the accompanying repository."
            ),
            label=(
                "tab:dense-mask-summary-"
                + ("mnist" if is_mnist else "non-mnist")
            ),
        )
    )
    print()


def print_tables(results: pd.DataFrame, *, latex: bool, relative: bool) -> None:
    """Print one detailed table per population, score, and removal fraction."""
    for is_mnist in (False, True):
        population_mask = results["model_type"].eq("mnistmlp")
        population = results.loc[population_mask == is_mnist]
        for score in SCORES:
            score_results = population.loc[population["score"].eq(score)]
            for fraction in sorted(score_results["fraction"].unique()):
                rows = table_rows(
                    results,
                    score=score,
                    fraction=float(fraction),
                    is_mnist=is_mnist,
                    latex=latex,
                )
                if not rows:
                    continue
                printer = print_latex_table if latex else print_markdown_table
                printer(
                    rows,
                    score=score,
                    fraction=float(fraction),
                    is_mnist=is_mnist,
                    relative=relative,
                )

        for fraction in sorted(population["fraction"].unique()):
            rows = score_comparison_rows(
                results,
                fraction=float(fraction),
                is_mnist=is_mnist,
            )
            if rows:
                print_score_comparison_table(
                    rows,
                    fraction=float(fraction),
                    is_mnist=is_mnist,
                    relative=relative,
                    latex=latex,
                )


def print_aggregate_tables(
    results: pd.DataFrame, *, latex: bool, ratio_statistic: str
) -> None:
    """Print one summary table for each model population."""
    for is_mnist in (False, True):
        rows = aggregate_rows(
            results,
            is_mnist=is_mnist,
            ratio_statistic=ratio_statistic,
        )
        if rows:
            print_aggregate_table(
                rows,
                is_mnist=is_mnist,
                latex=latex,
                ratio_statistic=ratio_statistic,
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workers", type=int,
        help="parallel parsing workers (default: CPU count; use 1 for sequential parsing)",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results/grad_based/dense_masks"),
        help=(
            "directory containing non-MNIST JSON files and a mnist/ "
            "subdirectory containing MNIST JSON files"
        ),
    )
    cache_group = parser.add_mutually_exclusive_group()
    cache_group.add_argument(
        "--cache",
        type=Path,
        default=DEFAULT_CACHE,
        help=f"iteration-level csv.gz result cache (default: {DEFAULT_CACHE})",
    )
    cache_group.add_argument(
        "--no-cache",
        dest="cache",
        action="store_const",
        const=None,
        help="parse raw result files without reading or writing a cache",
    )
    parser.add_argument(
        "--rebuild-cache",
        action="store_true",
        help="rebuild --cache from raw dense-mask results",
    )
    parser.add_argument(
        "--filter",
        choices=("all", "all_no_norms", "all_no_norms_no_sinks"),
        default="all",
        help="parameter filter to print (default: all)",
    )
    parser.add_argument(
        "--disable-groupbyseed",
        action="store_true",
        help="print every MNIST training seed separately instead of grouping seeds",
    )
    parser.add_argument(
        "--relative",
        action="store_true",
        help=(
            "divide every activation by the corresponding launch's iteration-zero "
            "activation, so each launch starts at 1"
        ),
    )
    parser.add_argument(
        "--print-latex-tables",
        action="store_true",
        help="print LaTeX tables instead of the default Markdown tables",
    )
    parser.add_argument(
        "--ratio-statistic",
        choices=("mean", "median"),
        default="mean",
        help="statistic used to aggregate per-model target/random ratios",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.rebuild_cache and args.cache is None:
        raise ValueError("--rebuild-cache cannot be used with --no-cache")
    results = load_results(
        args.results_dir,
        cache=args.cache,
        rebuild_cache=args.rebuild_cache,
        workers=args.workers,
    )
    results = results.loc[results["parameter_filter"].eq(args.filter)].copy()
    if results.empty:
        raise ValueError(f"no dense-mask results found for filter={args.filter}")
    if args.relative:
        results = make_relative(results)
    if not args.disable_groupbyseed:
        results = group_mnist_results_by_seed(results)
    print_aggregate_tables(
        results,
        latex=args.print_latex_tables,
        ratio_statistic=args.ratio_statistic,
    )
    print_tables(
        results,
        latex=args.print_latex_tables,
        relative=args.relative,
    )


if __name__ == "__main__":
    main()
