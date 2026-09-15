#!/usr/bin/env python3
"""Plot removed weights against evaluation performance for act-based results."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from fragile_weights.common import util


def mean_numbers(values: Mapping[str, Any], *, label: str) -> float:
    numbers = [float(value) for value in values.values() if value is not None]
    if not numbers:
        raise ValueError(f"{label} contains no numeric values")
    return sum(numbers) / len(numbers)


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

    if task is not None:
        try:
            return values[task]
        except KeyError as error:
            raise ValueError(
                f"accuracy task {task!r} not found; available tasks: {sorted(values)}"
            ) from error
    return mean_numbers(values, label="accuracy")


def perplexity_value(eval_results: Mapping[str, Any], task: str | None) -> float:
    perplexity = eval_results.get("ppl")
    if not isinstance(perplexity, Mapping):
        raise ValueError("evaluation has no perplexity results")
    values = {str(name): value for name, value in perplexity.items()}
    if task is not None:
        try:
            return float(values[task])
        except KeyError as error:
            raise ValueError(
                f"perplexity task {task!r} not found; available tasks: {sorted(values)}"
            ) from error
    return mean_numbers(values, label="perplexity")


def launch_label(experiment: Mapping[str, Any], path: Path) -> str:
    info = experiment.get("info", {})
    names = info.get("experiment_params_names", {})
    params = info.get("experiment_params", {})

    model = names.get("model", params.get("model", path.stem))
    model = Path(str(model)).name
    layer_type = names.get("la_layer_type", names.get("la_layers"))
    method = names.get("get_weights_fn", names.get("w_fn"))

    parts = [model]
    if layer_type is not None:
        parts.append(str(layer_type))
    if method is not None:
        parts.append(str(method))
    if params.get("rand_d1") or params.get("rand_d2"):
        parts.append("random")
    return ", ".join(parts)


def load_rows(paths: list[Path], metric: str, task: str | None) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for path in paths:
        experiment = util.load_lz4_msgpack_obj(path)
        label = launch_label(experiment, path)
        removed_weights = 0
        for position, inference in enumerate(experiment.get("inference_infos", [])):
            removed_weights += len(inference.get("weights_removed") or [])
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
                iteration = inference.get("iteration", position)
                raise ValueError(f"{path}, iteration {iteration}: {error}") from error
            rows.append(
                {
                    "path": str(path),
                    "launch": label,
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
    parser.add_argument(
        "--metric",
        choices=("accuracy", "perplexity"),
        default="accuracy",
        help="evaluation metric to plot (default: accuracy)",
    )
    parser.add_argument(
        "--task",
        help="specific accuracy or perplexity task; omit to average across tasks",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/act_based/plots/removed_weights_vs_eval.png"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = load_rows(args.result_files, args.metric, args.task)

    sns.set_theme(style="whitegrid")
    figure, axis = plt.subplots(figsize=(10, 6))
    sns.lineplot(
        data=data,
        x="removed_weights",
        y="value",
        hue="launch",
        style="launch",
        markers=True,
        dashes=False,
        sort=True,
        ax=axis,
    )

    metric_label = args.metric.capitalize()
    if args.task:
        metric_label += f" ({args.task})"
    axis.set_xlabel("Cumulative removed weights")
    axis.set_ylabel(metric_label)
    axis.set_title(f"Removed weights vs. {metric_label.lower()}")
    if args.metric == "perplexity" and (data["value"] > 0).all():
        axis.set_yscale("log")
    axis.legend(title="Experiment", bbox_to_anchor=(1.02, 1), loc="upper left")
    figure.tight_layout()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=200, bbox_inches="tight")
    plt.close(figure)
    print(args.output)


if __name__ == "__main__":
    main()
