#!/usr/bin/env python3
"""Plot cumulative removed weights against evaluation or maximum activations."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd
from eval_plotting import (
    ConfigFilter,
    add_filter_args,
    add_plot_output_args,
    make_relative,
    mean_numbers,
    model_family,
    plot_removed_vs_eval,
    task_value,
)

from fragile_weights.grad_based.result_frames import load_result_frames
from fragile_weights.grad_based.results import FragileWeightsLaunchResult

LabelField = tuple[str, str]


def parse_label_field(value: str) -> LabelField:
    """Parse a label field as CONFIG_KEY or CONFIG_KEY=DISPLAY_NAME."""
    key, separator, display_name = value.partition("=")
    if not key or (separator and not display_name):
        raise argparse.ArgumentTypeError(
            "label fields must have the form CONFIG_KEY or CONFIG_KEY=DISPLAY_NAME"
        )
    return key, display_name if separator else key


def filter_launch_files(paths: list[Path], filters: list[ConfigFilter]) -> list[Path]:
    """Keep launch files whose top-level config matches every filter.

    A JSON array of expected values is treated as an OR condition.
    """
    if not filters:
        return paths
    missing = object()
    matching = []
    for path in paths:
        config = FragileWeightsLaunchResult.load_config(path)
        if all(
            config.get(key, missing) in expected
            if isinstance(expected, list)
            else config.get(key, missing) == expected
            for key, expected in filters
        ):
            matching.append(path)
    if not matching:
        criteria = " ".join(f"{key}={value!r}" for key, value in filters)
        raise ValueError(f"no launch files match filters: {criteria}")
    return matching


def llm_accuracy(eval_result: Mapping[str, Any], task: str | None) -> float:
    accuracy = eval_result.get("acc")
    if not isinstance(accuracy, Mapping):
        raise ValueError("LLM evaluation has no accuracy results")
    values: dict[str, float] = {}
    for task_name, task_result in accuracy.items():
        if not isinstance(task_result, Mapping) or "value" not in task_result:
            raise ValueError(
                f"accuracy task {task_name!r} has an unexpected result format"
            )
        values[str(task_name)] = float(task_result["value"])
    return task_value(values, task, label="LLM accuracy")


def evaluation_value(
    eval_result: Mapping[str, Any],
    *,
    is_llm: bool,
    llm_metric: str,
    task: str | None,
) -> float:
    if not is_llm:
        try:
            return float(eval_result["accuracy"])
        except KeyError as error:
            raise ValueError("non-LLM evaluation has no accuracy") from error

    if llm_metric == "accuracy":
        return llm_accuracy(eval_result, task)
    perplexity = eval_result.get("ppl")
    if isinstance(perplexity, Mapping):
        return mean_numbers(perplexity, label="LLM perplexity")
    if perplexity is None:
        raise ValueError("LLM evaluation has no perplexity results")
    return float(perplexity)


def load_rows(
    paths: list[Path],
    llm_metric: str,
    task: str | None,
    fallback_mode: str | None = None,
    activations: bool = False,
    label_fields: list[LabelField] | None = None,
) -> pd.DataFrame:
    iterations = load_result_frames(paths, include_activations=activations).iterations
    label_fields = label_fields or []
    configs = {path: FragileWeightsLaunchResult.load_config(path) for path in paths}
    values: list[float]
    if activations:
        iterations = iterations.loc[iterations["max_activation"].notna()].copy()
        values = iterations["max_activation"].astype(float).tolist()
        if not values:
            raise ValueError("the launch files contain no activation results")
    else:
        iterations = iterations.loc[iterations["eval_result"].notna()].copy()
        values = []
        for row in iterations.itertuples(index=False):
            try:
                values.append(
                    evaluation_value(
                        row.eval_result,
                        is_llm=(row.model_type or fallback_mode) == "llm",
                        llm_metric=llm_metric,
                        task=task,
                    )
                )
            except ValueError as error:
                message = f"{row.path}, iteration {row.iteration}: {error}"
                raise ValueError(message) from error
        if not values:
            raise ValueError("the launch files contain no usable evaluation results")

    def launch_label(row: pd.Series) -> str:
        label = Path(row["model"]).name
        config = configs[row["path"]]
        for field, display_name in label_fields:
            if field not in config:
                raise ValueError(f"label field {field!r} not found in {row['path']}")
            label += f", {display_name}={config[field]}"
        if row["replay_randomize"]:
            label += f", random x{row['replay_x_factor']}"
        return label

    iterations["launch"] = iterations.apply(launch_label, axis=1)
    iterations["model_family"] = iterations["model"].map(model_family)
    iterations["value"] = values
    iterations.drop(columns=["eval_result"], inplace=True)
    print(iterations.to_string())

    return iterations.rename(columns={"cumulative_removed": "removed_weights"})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("launch_files", type=Path, nargs="+")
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
        help="plot the mean across seeds with a min/max band",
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
    if args.activations and args.task:
        raise ValueError("--task cannot be used with --activations")
    if args.task and args.llm_metric != "accuracy":
        raise ValueError("--task can only be used with --llm-metric accuracy")

    launch_files = filter_launch_files(args.launch_files, args.filters)
    data = load_rows(
        launch_files,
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
