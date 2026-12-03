#!/usr/bin/env python3
"""Print removal statistics and per-iteration evaluation for a launch result."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from scripts.print_grad_based_results import evaluation_summary
from scripts.result_frames import ResultFrames, load_result_frames


def format_int(value: int) -> str:
    return f"{value:,}"


def removal_summary(
    removals: pd.DataFrame,
    *,
    iteration: int | None = None,
    through_iteration: int | None = None,
) -> pd.DataFrame:
    """Aggregate parameter rows for one iteration or an inclusive range."""
    if iteration is not None:
        removals = removals.loc[removals["iteration"].eq(iteration)]
    elif through_iteration is not None:
        removals = removals.loc[removals["iteration"].le(through_iteration)]

    summary = removals.groupby(
        ["parameter", "layer_type", "selected"], as_index=False
    ).agg(n_removed=("n_removed", "sum"), n_weights=("n_weights", "first"))
    summary["relative"] = summary["n_removed"] / summary["n_weights"]
    return summary.sort_values(
        ["relative", "n_removed", "parameter"],
        ascending=[False, False, True],
    )


def parameter_scope_sizes(removals: pd.DataFrame) -> tuple[int, int] | None:
    """Return selected and global sizes from the iteration-zero catalog."""
    catalog = removals.loc[removals["iteration"].eq(0)]
    if catalog.empty or not catalog["selected"].any():
        return None
    selected = int(catalog.loc[catalog["selected"], "n_weights"].sum())
    global_ = int(catalog["n_weights"].sum())
    return selected, global_


def print_stats(
    title: str,
    summary: pd.DataFrame,
    scope_sizes: tuple[int, int] | None,
) -> None:
    print(f"\n{title}")
    if summary.empty:
        print("  No removal statistics recorded.")
        return

    total_removed = int(summary["n_removed"].sum())
    if scope_sizes is None:
        represented_weights = int(summary["n_weights"].sum())
        print(
            f"  Removed: {format_int(total_removed)} / "
            f"{format_int(represented_weights)} "
            f"({total_removed / represented_weights:.4%})"
        )
    else:
        selected_weights, global_weights = scope_sizes
        print(f"  Removed weights: {format_int(total_removed)}")
        print(
            f"  Relative to selected: {total_removed / selected_weights:.4%} "
            f"({format_int(total_removed)} / {format_int(selected_weights)})"
        )
        print(
            f"  Relative to global:   {total_removed / global_weights:.4%} "
            f"({format_int(total_removed)} / {format_int(global_weights)})"
        )

    table = summary.rename(
        columns={
            "layer_type": "physical role",
            "n_removed": "removed",
            "n_weights": "weights",
        }
    )[["parameter", "physical role", "removed", "weights", "relative"]]
    parameter_width = max(len("parameter"), int(table["parameter"].str.len().max()))
    role_width = max(
        len("physical role"), int(table["physical role"].str.len().max())
    )
    print(
        table.to_string(
            index=False,
            header=[
                "parameter".ljust(parameter_width),
                "physical role".ljust(role_width),
                "removed",
                "weights",
                "relative",
            ],
            formatters={
                "parameter": lambda value: value.ljust(parameter_width),
                "physical role": lambda value: value.ljust(role_width),
                "removed": format_int,
                "weights": format_int,
                "relative": lambda value: f"{value:.4%}",
            },
        )
    )


def evaluation_for_display(
    eval_result: object,
    *,
    model_type: str,
    aggregate: bool = True,
) -> object:
    """Aggregate LLM task accuracy and perplexity unless explicitly disabled."""
    if aggregate and model_type.lower() == "llm":
        return evaluation_summary(eval_result, model_type=model_type)
    return eval_result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("launch_file", type=Path, help="launch-result JSON file")
    parser.add_argument(
        "--per-iteration",
        action="store_true",
        help="also print a separate table for every recorded iteration",
    )
    parser.add_argument(
        "--n-iters",
        type=int,
        help="include removals through this iteration (inclusive)",
    )
    parser.add_argument(
        "--no-eval-aggregation",
        action="store_false",
        dest="eval_aggregation",
        help=(
            "print raw per-task LLM accuracy and per-dataset perplexity instead "
            "of their averages"
        ),
    )
    parser.set_defaults(eval_aggregation=True)
    return parser.parse_args()


def validate_iteration_limit(frames: ResultFrames, n_iters: int | None) -> None:
    if n_iters is None:
        return
    if not frames.iterations["iteration"].eq(n_iters).any():
        raise ValueError(f"launch has no iteration {n_iters}")


def main() -> None:
    args = parse_args()
    frames = load_result_frames([args.launch_file])
    validate_iteration_limit(frames, args.n_iters)
    metadata = frames.iterations.iloc[0]

    print(f"Launch: {args.launch_file}")
    for label, column in (
        ("Type", "model_type"),
        ("Model", "model"),
        ("Score", "score"),
        ("Mask Variant", "variant"),
    ):
        if metadata[column]:
            print(f"{label}: {metadata[column]}")

    scope_sizes = parameter_scope_sizes(frames.removals)
    title = "Total" + (
        f" through iteration {args.n_iters}" if args.n_iters is not None else ""
    )
    print_stats(
        title,
        removal_summary(frames.removals, through_iteration=args.n_iters),
        scope_sizes,
    )

    iterations = frames.iterations
    if args.n_iters is not None:
        iterations = iterations.loc[iterations["iteration"].le(args.n_iters)]

    print("\nEvaluation by iteration")
    for row in iterations.itertuples(index=False):
        evaluation = evaluation_for_display(
            row.eval_result,
            model_type=str(row.model_type),
            aggregate=args.eval_aggregation,
        )
        if evaluation is None:
            values = "unavailable"
        elif isinstance(evaluation, dict):
            values = ", ".join(
                f"{key}={value}" for key, value in evaluation.items()
            )
        else:
            values = str(evaluation)
        print(f"  Iteration {row.iteration}: {values}")

    if args.per_iteration:
        for iteration in iterations["iteration"]:
            print_stats(
                f"Iteration {iteration}",
                removal_summary(frames.removals, iteration=int(iteration)),
                scope_sizes,
            )


if __name__ == "__main__":
    main()
