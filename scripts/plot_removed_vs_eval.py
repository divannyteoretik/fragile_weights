#!/usr/bin/env python3
"""Plot cumulative removed weights against evaluation or maximum activations."""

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
        build_gradient_result_table,
        filter_result_table,
        load_or_build_gradient_result_table,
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
        build_gradient_result_table,
        filter_result_table,
        load_or_build_gradient_result_table,
    )

LabelField = tuple[str, str]

DEFAULT_CACHE = Path("assets/derived/grad_based/sparse_experiments.csv.gz")


def parse_label_field(value: str) -> LabelField:
    """Parse a label field as CONFIG_KEY or CONFIG_KEY=DISPLAY_NAME."""
    key, separator, display_name = value.partition("=")
    if not key or (separator and not display_name):
        raise argparse.ArgumentTypeError(
            "label fields must have the form CONFIG_KEY or CONFIG_KEY=DISPLAY_NAME"
        )
    return key, display_name if separator else key


def load_cached_rows(
    table: pd.DataFrame,
    llm_metric: str,
    task: str | None,
    fallback_mode: str | None = None,
    activations: bool = False,
    label_fields: list[LabelField] | None = None,
) -> pd.DataFrame:
    label_fields = label_fields or []
    metric_column = (
        "max_activation"
        if activations
        else f"{llm_metric}.{task}"
        if task
        else llm_metric
    )
    if metric_column not in table.columns:
        raise ValueError(f"cached results contain no {metric_column!r} column")
    table = table.loc[table[metric_column].notna()].copy()
    if table.empty:
        raise ValueError("the cached results contain no usable metric values")

    def launch_label(row: pd.Series) -> str:
        label = Path(row["model"]).name
        for field, display_name in label_fields:
            column = f"config.{field}"
            if column not in table.columns or pd.isna(row[column]):
                raise ValueError(
                    f"label field {field!r} not found for {row['source_path']}"
                )
            label += f", {display_name}={row[column]}"
        if row.get("replay_randomize", False):
            label += f", random x{row['replay_x_factor']}"
        return label

    table["launch"] = table.apply(launch_label, axis=1)
    table["model_family"] = table["model"].map(model_family)
    table["value"] = table[metric_column].astype(float)
    table.rename(columns={"source_path": "path"}, inplace=True)
    print(table.to_string())
    return table


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "launch_files",
        type=Path,
        nargs="*",
        help="raw launch files; omit to use every row in --cache",
    )
    add_filter_args(
        parser,
        "only plot launches whose config matches every KEY=VALUE filter; "
        'use a JSON array for OR, e.g. type=["resnet","vit"]',
    )
    parser.add_argument(
        "--mode",
        choices=("llm", "mnistmlp", "resnet", "stable-diffusion", "vit"),
        help="model mode to use when it is missing from a launch config",
    )
    parser.add_argument(
        "--label-field",
        "--label-fields",
        dest="label_fields",
        action="extend",
        nargs="+",
        type=parse_label_field,
        default=[],
        metavar="KEY[=NAME]",
        help=(
            "append top-level config fields as NAME=VALUE to each launch label; "
            "NAME defaults to KEY"
        ),
    )
    parser.add_argument(
        "--activations",
        action="store_true",
        help=(
            "plot the maximum activation across all collected layers at each "
            "iteration instead of evaluation accuracy"
        ),
    )
    parser.add_argument(
        "--llm-metric",
        choices=("accuracy", "perplexity"),
        default="accuracy",
        help="metric to use for LLM launches (default: accuracy)",
    )
    parser.add_argument(
        "--task",
        help="specific LLM accuracy task; omit to average across tasks",
    )
    parser.add_argument(
        "--relative",
        action="store_true",
        help=(
            "divide every value by the corresponding launch's iteration-zero "
            "value, so each launch starts at 1"
        ),
    )
    parser.add_argument(
        "--group-by-seed",
        action="store_true",
        help=(
            "plot the mean across seeds, with a shaded band spanning the "
            "observed minimum and maximum at each removal count"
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
        help="parse the supplied launch files without reading or writing a cache",
    )
    parser.add_argument(
        "--rebuild-cache",
        action="store_true",
        help="rebuild --cache from the supplied launch files",
    )
    parser.add_argument(
        "--y-log-scale",
        "--log-scale",
        action="store_true",
        help="use a logarithmic y-axis",
    )
    add_plot_output_args(parser, "results/plots/plot_removed_weights_vs_eval.png")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.rebuild_cache and args.cache is None:
        raise ValueError("--rebuild-cache cannot be used with --no-cache")
    if args.cache is None and not args.launch_files:
        raise ValueError("--no-cache requires at least one launch file")
    if args.activations and args.task:
        raise ValueError("--task cannot be used with --activations")
    if args.task and args.llm_metric != "accuracy":
        raise ValueError("--task can only be used with --llm-metric accuracy")

    table = (
        build_gradient_result_table(args.launch_files)
        if args.cache is None
        else load_or_build_gradient_result_table(
            args.launch_files, args.cache, rebuild=args.rebuild_cache
        )
    )
    table = filter_result_table(table, args.filters, prefixes=("config",))
    data = load_cached_rows(
        table,
        args.llm_metric,
        args.task,
        fallback_mode=args.mode,
        activations=args.activations,
        label_fields=args.label_fields,
    )
    metric_label = (
        "Maximum activation"
        if args.activations
        else "Perplexity"
        if args.llm_metric == "perplexity"
        else f"Accuracy ({args.task})"
        if args.task
        else "Accuracy"
    )
    if args.relative:
        data = make_relative(data)
        metric_label = f"Relative {metric_label.lower()}"
    model_types = data["model_type"].fillna("")
    is_llm = model_types.eq("llm") | (model_types.eq("") & (args.mode == "llm"))
    plot_removed_vs_eval(
        data,
        metric_label=metric_label,
        output=args.output,
        log_scale=(
            args.y_log_scale
            or (not args.activations and args.llm_metric == "perplexity")
        ),
        group_by_seed=args.group_by_seed,
        llm_accuracy=(
            not args.activations
            and not args.relative
            and args.llm_metric == "accuracy"
            and is_llm.all()
        ),
        ylimit=(args.ylimit[0], args.ylimit[1]) if args.ylimit is not None else None,
        add_pgf=args.add_pgf,
    )


if __name__ == "__main__":
    main()
