#!/usr/bin/env python3
"""Plot removed weights against evaluation performance for act-based results."""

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
    model_family,
    plot_removed_vs_eval,
    task_value,
)

from fragile_weights.common import util


def filter_result_files(paths: list[Path], filters: list[ConfigFilter]) -> list[Path]:
    """Keep files whose raw or named experiment parameters match all filters."""
    if not filters:
        return paths
    missing = object()
    matching = []
    for path in paths:
        experiment = util.load_lz4_msgpack_obj(path)
        info = experiment.get("info", {})
        params = info.get("experiment_params", {})
        names = info.get("experiment_params_names", {})
        if all(
            params.get(key, missing) == expected or names.get(key, missing) == expected
            for key, expected in filters
        ):
            matching.append(path)
    if not matching:
        criteria = " ".join(f"{key}={value!r}" for key, value in filters)
        raise ValueError(f"no result files match filters: {criteria}")
    return matching


def activation_maxabs(activation_info: Mapping[str, Any]) -> float:
    """Return the largest saved transformer-block activation."""
    topk = activation_info.get("transformer_block_topk")
    if not isinstance(topk, list) or not topk or not isinstance(topk[0], Mapping):
        raise ValueError("activation info contains no saved transformer_block_topk")
    maximum = topk[0].get("value")
    if maximum is None:
        raise ValueError("first transformer_block_topk record has no value")
    return abs(float(maximum))


def accuracy_value(eval_results: Mapping[str, Any], task: str | None) -> float:
    """Read an accuracy task, or the mean of all tasks, from lm-eval output."""
    accuracy = eval_results.get("acc")
    if not isinstance(accuracy, Mapping):
        raise ValueError("evaluation has no accuracy results")

    # Act-based result files contain the raw lm-eval result under `results`.
    task_results = accuracy.get("results", accuracy)
    if not isinstance(task_results, Mapping):
        raise ValueError("accuracy results have an unexpected format")

    values: dict[str, float] = {}
    for task_name, result in task_results.items():
        if not isinstance(result, Mapping):
            raise ValueError(f"accuracy task {task_name!r} has an unexpected format")
        value = result.get("acc,none", result.get("acc"))
        if value is None:
            raise ValueError(f"accuracy task {task_name!r} has no accuracy value")
        values[str(task_name)] = float(value)

    return task_value(values, task, label="accuracy")


def perplexity_value(eval_results: Mapping[str, Any], task: str | None) -> float:
    perplexity = eval_results.get("ppl")
    if not isinstance(perplexity, Mapping):
        raise ValueError("evaluation has no perplexity results")
    values = {str(name): value for name, value in perplexity.items()}
    return task_value(values, task, label="perplexity")


def experiment_model(experiment: Mapping[str, Any], path: Path) -> str:
    """Return the configured model name, falling back to the result filename."""
    info = experiment.get("info", {})
    names = info.get("experiment_params_names", {})
    params = info.get("experiment_params", {})
    return str(names.get("model", params.get("model", path.stem)))


def launch_label(experiment: Mapping[str, Any], path: Path) -> str:
    info = experiment.get("info", {})
    params = info.get("experiment_params", {})

    model = Path(experiment_model(experiment, path)).name
    parts = [model]
    if params.get("rand_d1") or params.get("rand_d2"):
        parts.append("random")
    return ", ".join(parts)


def load_rows(paths: list[Path], metric: str, task: str | None) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for path in paths:
        experiment = util.load_lz4_msgpack_obj(path)
        label = launch_label(experiment, path)
        family = model_family(experiment_model(experiment, path))
        removed_weights = 0
        for position, inference in enumerate(experiment.get("inference_infos", [])):
            removed_weights += len(inference.get("weights_removed") or [])
            iteration = inference.get("iteration", position)
            if metric == "maxabs":
                activation_info = inference.get("activation_info") or {}
                try:
                    value = activation_maxabs(activation_info)
                except ValueError as error:
                    raise ValueError(
                        f"{path}, iteration {iteration}: {error}"
                    ) from error
            else:
                eval_results = inference.get("eval_results")
                if not eval_results:
                    continue
                try:
                    value = (
                        accuracy_value(eval_results, task)
                        if metric == "accuracy"
                        else perplexity_value(eval_results, task)
                    )
                except ValueError as error:
                    raise ValueError(
                        f"{path}, iteration {iteration}: {error}"
                    ) from error
            rows.append(
                {
                    "path": str(path),
                    "launch": label,
                    "model_family": family,
                    "iteration": inference.get("iteration", position),
                    "removed_weights": removed_weights,
                    "value": value,
                }
            )

    if not rows:
        raise ValueError("the result files contain no usable evaluation results")
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_files", type=Path, nargs="+")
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
    add_plot_output_args(parser, "results/plots/plot_act_removed_weights_vs_eval.png")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.metric == "maxabs" and args.task:
        raise ValueError("--task cannot be used with --metric maxabs")
    result_files = filter_result_files(args.result_files, args.filters)
    data = load_rows(result_files, args.metric, args.task)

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
