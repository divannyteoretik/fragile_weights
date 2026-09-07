#!/usr/bin/env python3
"""Plot cumulative removed weights against evaluation performance."""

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

from fragile_weights.grad_based.result_frames import load_result_frames


def mean_numbers(values: Mapping[str, Any], *, label: str) -> float:
    numbers = [float(value) for value in values.values() if value is not None]
    if not numbers:
        raise ValueError(f"{label} contains no numeric values")
    return sum(numbers) / len(numbers)


def llm_accuracy(eval_result: Mapping[str, Any], task: str | None) -> float:
    accuracy = eval_result.get("acc")
    if not isinstance(accuracy, Mapping):
        raise ValueError("LLM evaluation has no accuracy results")
    task_results = accuracy.get("results", accuracy)
    if not isinstance(task_results, Mapping):
        raise ValueError("LLM accuracy results have an unexpected format")

    values: dict[str, float] = {}
    for task_name, task_result in task_results.items():
        if not isinstance(task_result, Mapping) or "acc,none" not in task_result:
            continue
        values[str(task_name)] = float(task_result["acc,none"])
    if task is not None:
        try:
            return values[task]
        except KeyError as error:
            raise ValueError(
                f"accuracy task {task!r} not found; available tasks: {sorted(values)}"
            ) from error
    return mean_numbers(values, label="LLM accuracy")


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


def load_rows(paths: list[Path], llm_metric: str, task: str | None) -> pd.DataFrame:
    iterations = load_result_frames(paths).iterations
    iterations = iterations.loc[iterations["eval_result"].notna()].copy()
    values: list[float] = []
    for row in iterations.itertuples(index=False):
        try:
            values.append(
                evaluation_value(
                    row.eval_result,
                    is_llm=row.model_type == "llm",
                    llm_metric=llm_metric,
                    task=task,
                )
            )
        except ValueError as error:
            message = f"{row.path}, iteration {row.iteration}: {error}"
            raise ValueError(message) from error
    if not values:
        raise ValueError("the launch files contain no usable evaluation results")

    iterations["launch"] = iterations.apply(
        lambda row: f"{Path(row['model']).name}, {row['score']}", axis=1
    )
    iterations["value"] = values
    return iterations.rename(columns={"cumulative_removed": "removed_weights"})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("launch_files", type=Path, nargs="+")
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
        "--output",
        type=Path,
        default=Path("results/grad_based/plots/removed_weights_vs_eval.png"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.task and args.llm_metric != "accuracy":
        raise ValueError("--task can only be used with --llm-metric accuracy")

    data = load_rows(args.launch_files, args.llm_metric, args.task)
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
        sort=False,
        ax=axis,
    )
    metric_label = (
        "Perplexity"
        if args.llm_metric == "perplexity"
        else f"Accuracy ({args.task})" if args.task else "Accuracy"
    )
    axis.set_xlabel("Cumulative removed weights")
    axis.set_ylabel(metric_label)
    axis.set_title(f"Removed weights vs. {metric_label.lower()}")
    if args.llm_metric == "perplexity" and (data["value"] > 0).all():
        axis.set_yscale("log")
    axis.legend(title="Launch", bbox_to_anchor=(1.02, 1), loc="upper left")
    figure.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=200, bbox_inches="tight")
    plt.close(figure)
    print(args.output)


if __name__ == "__main__":
    main()
