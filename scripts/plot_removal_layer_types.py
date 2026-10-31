#!/usr/bin/env python3
"""Plot the distribution of parameter types affected by weight removal."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.ticker import PercentFormatter

if __package__:
    from scripts.eval_plotting import add_plot_output_args, save_figure
    from scripts.result_frames import load_result_frames
else:
    from eval_plotting import add_plot_output_args, save_figure
    from result_frames import load_result_frames

matplotlib.use("Agg")
matplotlib.rcParams.update({"pgf.texsystem": "pdflatex", "pgf.rcfonts": False})


def load_distribution(paths: list[Path], iterations: str) -> pd.DataFrame:
    removals = load_result_frames(paths).removals
    removals = removals.loc[
        removals["iteration"].gt(0) & removals["n_removed"].gt(0)
    ].copy()
    if iterations == "first" and not removals.empty:
        first = removals.groupby("launch")["iteration"].transform("min")
        removals = removals.loc[removals["iteration"].eq(first)]
    if removals.empty:
        raise ValueError("the launch files contain no removals in the selected scope")

    return removals.groupby(["launch", "layer_type"], as_index=False)["n_removed"].sum()


def load_model_weight_count(paths: list[Path]) -> int:
    """Return the total target-model weight count across supplied launches."""
    removals = load_result_frames(paths).removals
    catalog = removals.loc[removals["iteration"].eq(0)]
    if catalog.empty:
        raise ValueError(
            "the launch files have no iteration-zero parameter catalog; "
            "rerun them with the current result format"
        )
    return int(catalog["n_weights"].sum())


def plot_distribution(
    distribution: pd.Series,
    *,
    output: Path,
    title: str,
    xlabel: str,
    add_pgf: bool = False,
) -> None:
    """Write a horizontal percentage-bar plot."""
    distribution = distribution.sort_values()
    colors = sns.color_palette("tab10", n_colors=len(distribution))
    figure, axis = plt.subplots(figsize=(10, max(4, 0.6 * len(distribution) + 2)))
    axis.barh(
        distribution.index,
        distribution.values,
        color=colors,
        edgecolor="black",
        linewidth=0.4,
    )
    label_offset = max(0.002, float(distribution.max()) * 0.02)
    for position, fraction in enumerate(distribution.values):
        axis.text(
            fraction + label_offset,
            position,
            f"{fraction:.2%}",
            va="center",
        )
    axis.xaxis.set_major_formatter(PercentFormatter(1.0))
    axis.set_xlabel(xlabel)
    axis.set_ylabel("Parameter type")
    axis.set_xlim(0, max(float(distribution.max()) + 4 * label_offset, 0.01))
    axis.set_title(title)
    figure.tight_layout()
    save_figure(figure, output, add_pgf=add_pgf)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("launch_files", type=Path, nargs="+")
    parser.add_argument(
        "--iterations",
        choices=("first", "all"),
        default="all",
        help="use the first removal iteration or all iterations (default: all)",
    )
    add_plot_output_args(
        parser,
        "results/plots/plot_removal_layer_type_distribution.png",
        include_ylimit=False,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = load_distribution(args.launch_files, args.iterations)
    removed_by_type = data.groupby("layer_type")["n_removed"].sum()
    model_weight_count = load_model_weight_count(args.launch_files)
    scope = (
        "first removal iteration" if args.iterations == "first" else "all iterations"
    )

    sns.set_theme(style="whitegrid")
    plot_distribution(
        removed_by_type / model_weight_count,
        output=args.output.with_name("plot_removal_layer_types_vs_model.png"),
        title=f"Layer-type removals relative to model size ({scope})",
        xlabel="Fraction of all model weights",
        add_pgf=args.add_pgf,
    )
    plot_distribution(
        removed_by_type / removed_by_type.sum(),
        output=args.output,
        title=f"Layer-type share of removed weights ({scope})",
        xlabel="Fraction of all removed weights",
        add_pgf=args.add_pgf,
    )


if __name__ == "__main__":
    main()
