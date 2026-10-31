#!/usr/bin/env python3
"""Plot removed weights against evaluation performance for act-based results."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

if __package__:
    from scripts.eval_plotting import (
        add_filter_args,
        add_plot_output_args,
        make_relative,
        model_family,
        plot_removed_vs_eval,
    )
    from scripts.result_tables import (
        build_activation_result_table,
        filter_result_table,
        load_or_build_activation_result_table,
    )
else:
    from eval_plotting import (
        add_filter_args,
        add_plot_output_args,
        make_relative,
        model_family,
        plot_removed_vs_eval,
    )
    from result_tables import (
        build_activation_result_table,
        filter_result_table,
        load_or_build_activation_result_table,
    )

DEFAULT_CACHE = Path("assets/derived/act_based/exp_03_breaking_models.csv.gz")


def load_cached_rows(
    table: pd.DataFrame, metric: str, task: str | None
) -> pd.DataFrame:
    metric_column = (
        "max_activation"
        if metric == "maxabs"
        else f"{metric}.{task}"
        if task
        else metric
    )
    if metric_column not in table.columns:
        raise ValueError(f"cached results contain no {metric_column!r} column")
    table = table.loc[table[metric_column].notna()].copy()
    if table.empty:
        raise ValueError("the cached results contain no usable metric values")

    table["path"] = table["source_path"]
    table["launch"] = table.apply(
        lambda row: ", ".join(
            [Path(row["model"]).name]
            + (["random"] if row.get("randomized", False) else [])
        ),
        axis=1,
    )
    table["model_family"] = table["model"].map(model_family)
    table["value"] = table[metric_column].astype(float)
    return table


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "result_files",
        type=Path,
        nargs="*",
        help="raw result files; omit to use every row in --cache",
    )
    add_filter_args(
        parser,
        "only plot results whose raw or named experiment parameters "
        "match every KEY=VALUE filter",
    )
    parser.add_argument(
        "--metric",
        choices=("accuracy", "perplexity", "maxabs"),
        default="accuracy",
        help="metric to plot (default: accuracy)",
    )
    parser.add_argument(
        "--task",
        help="specific accuracy or perplexity task; omit to average across tasks",
    )
    parser.add_argument(
        "--relative",
        action="store_true",
        help="divide values by each launch's iteration-zero value",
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
        help="parse the supplied result files without reading or writing a cache",
    )
    parser.add_argument(
        "--rebuild-cache",
        action="store_true",
        help="rebuild --cache from the supplied result files",
    )
    add_plot_output_args(parser, "results/plots/plot_act_removed_weights_vs_eval.png")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.rebuild_cache and args.cache is None:
        raise ValueError("--rebuild-cache cannot be used with --no-cache")
    if args.cache is None and not args.result_files:
        raise ValueError("--no-cache requires at least one result file")
    if args.metric == "maxabs" and args.task:
        raise ValueError("--task cannot be used with --metric maxabs")
    table = (
        build_activation_result_table(args.result_files)
        if args.cache is None
        else load_or_build_activation_result_table(
            args.result_files, args.cache, rebuild=args.rebuild_cache
        )
    )
    table = filter_result_table(
        table, args.filters, prefixes=("param", "param_name")
    )
    data = load_cached_rows(table, args.metric, args.task)

    metric_label = (
        "Maximum absolute activation"
        if args.metric == "maxabs"
        else args.metric.capitalize()
    )
    if args.task:
        metric_label += f" ({args.task})"
    if args.relative:
        data = make_relative(data)
        metric_label = f"Relative {metric_label.lower()}"
    plot_removed_vs_eval(
        data,
        metric_label=metric_label,
        output=args.output,
        log_scale=args.metric == "perplexity",
        llm_accuracy=args.metric == "accuracy" and not args.relative,
        ylimit=(args.ylimit[0], args.ylimit[1]) if args.ylimit else None,
        add_pgf=args.add_pgf,
    )


if __name__ == "__main__":
    main()
