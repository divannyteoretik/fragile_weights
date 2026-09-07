#!/usr/bin/env python3
"""Plot maximum activations from ``dense_mask_experiment.py`` results.

Four figures are written: one for each gradient score, separately for the
non-MNIST and MNIST models. Each figure has one panel per dense-removal
fraction and five bars per model (baseline, usual, random, inverse, and inverse
random). MNIST training seeds are grouped by default; pass
``--disable-groupbyseed`` to plot each seed separately. Bars show the median,
with error bars spanning the minimum and maximum observations.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from fragile_weights.grad_based.result_frames import load_result_frames

SCORES = ("abs_grad_x_w", "neg_grad_x_w")
VARIANTS = ("baseline", "usual", "random", "inverse", "random_inverse")

WONG_PALETTE = [
    "#000000",  # Black
    "#E69F00",  # Orange
    "#56B4E9",  # Sky Blue
    "#009E73",  # Bluish Green
    "#F0E442",  # Yellow
    "#0072B2",  # Blue
    "#D55E00",  # Vermillion
    "#CC79A7",  # Reddish Purple
]
LABELS = {
    "baseline": "Baseline",
    "usual": "Usual removal",
    "inverse": "Inverse removal",
    "random": "Random removal",
    "random_inverse": "Inverse random removal",
}
MODEL_ORDER = {"llm": 0, "resnet": 1, "vit": 2}


def load_results(results_dir: Path) -> pd.DataFrame:
    """Select baseline and final activation observations from shared frames."""
    paths = sorted(results_dir.glob("*.json"))
    if not paths:
        raise FileNotFoundError(f"no JSON results found in {results_dir}")

    iterations = load_result_frames(paths, include_activations=True).iterations
    eligible = iterations.loc[
        iterations["score"].isin(SCORES)
        & iterations["variant"].isin(VARIANTS[1:])
        & iterations["dense_fraction"].gt(0)
    ]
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


def non_mnist_label(model: str, model_type: str) -> str:
    names = {"llm": "GPT-2", "resnet": "ResNet-34", "vit": "ViT (DeiT-small)"}
    return names.get(model_type, Path(model).name)


MNIST_MODEL_PATTERN = re.compile(
    r"optimizer_([^_/]+)__lr_([^_/]+)__seed_([^/]+)/accuracy_([0-9.]+)\.pt$"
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
    """Make a compact checkpoint or seed-group label."""
    match = MNIST_MODEL_PATTERN.search(model)
    if not match:
        return Path(model).name
    optimizer, lr, seed, accuracy = match.groups()
    lr = lr.removeprefix("0")
    accuracy = accuracy.removeprefix("0")
    seed_label = "" if seed == "all" else f" s{seed}"
    return f"{optimizer.upper()} {lr}{seed_label} a{accuracy}"


def model_sort_key(model: str, model_type: str, *, is_mnist: bool) -> Any:
    if not is_mnist:
        return MODEL_ORDER.get(model_type, 99), model
    match = MNIST_MODEL_PATTERN.search(model)
    if not match:
        return (model,)
    optimizer, lr, seed, accuracy = match.groups()
    seed_order = -1 if seed == "all" else int(seed)
    return float(accuracy), optimizer, float(lr), seed_order


def min_max(values: pd.Series) -> tuple[float, float]:
    """Return the observed range for a seaborn error bar."""
    return float(values.min()), float(values.max())


def plot_score(
    results: pd.DataFrame,
    score: str,
    output_path: Path,
    *,
    is_mnist: bool,
) -> None:
    population_mask = results["model_type"].eq("mnistmlp")
    subset = results.loc[
        (population_mask == is_mnist) & results["score"].eq(score)
    ].copy()
    if subset.empty:
        print("no mnist results for score, skipping it", score)
        return

    model_types = subset.drop_duplicates("model").set_index("model")["model_type"]
    models = sorted(
        subset["model"].unique(),
        key=lambda model: model_sort_key(
            model, model_types[model], is_mnist=is_mnist
        ),
    )
    label_for = {
        model: mnist_label(model)
        if is_mnist
        else non_mnist_label(model, model_types[model])
        for model in models
    }
    subset["model_label"] = subset["model"].map(label_for)
    model_labels = [label_for[model] for model in models]
    fractions = sorted(subset["fraction"].unique())

    sns.set_theme(style="whitegrid")
    grid = sns.catplot(
        data=subset,
        kind="bar",
        x="model_label",
        y="activation",
        hue="variant",
        col="fraction",
        order=model_labels,
        hue_order=VARIANTS,
        estimator=np.median,
        errorbar=min_max,
        # palette=sns.color_palette("colorblind"),
        palette=WONG_PALETTE,
        capsize=0.12,
        edgecolor="black",
        linewidth=0.5,
        legend_out=False,
        sharey=False,
    )

    for ax, fraction in zip(grid.axes.flat, fractions, strict=True):
        ax.set_title(f"Dense removal: {100 * fraction:g}%")
        ax.set_xlabel("Model")
        ax.tick_params(
            axis="x",
            rotation=55 if is_mnist else 0,
        )
        for label in ax.get_xticklabels():
            label.set_horizontalalignment("right" if is_mnist else "center")
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        # gpt outliers are ~2500, so we use log scale
        # mnist are relatively small
        if not is_mnist:
            ax.set_yscale("log")

    grid.set_ylabels("Maximum activation" + ("" if is_mnist else " (log scale)"))
    if grid.legend is not None:
        for text in grid.legend.texts:
            text.set_text(LABELS[text.get_text()])
        sns.move_legend(
            grid,
            "upper center",
            bbox_to_anchor=(0.5, 0.95),
            ncol=5,
            frameon=False,
        )

    population = "MNIST models" if is_mnist else "GPT, ResNet, and ViT"
    grid.figure.suptitle(
        f"Dense-mask maximum activations — {score} — {population}", y=0.995
    )
    width_per_model = 1.05 if is_mnist else 2.1
    facet_width = max(10.0, width_per_model * len(models))
    grid.figure.set_size_inches(
        facet_width * len(fractions), 7.0 if is_mnist else 6.0
    )
    grid.figure.tight_layout(rect=(0, 0, 1, 0.88))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    grid.figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(grid.figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results/grad_based/dense_masks"),
        help="directory containing dense-mask JSON files",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/grad_based/dense_masks/plots"),
        help="directory in which PNG figures are written",
    )
    parser.add_argument(
        "--disable-groupbyseed",
        action="store_true",
        help="plot every MNIST training seed separately instead of grouping seeds",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = load_results(args.results_dir)
    if not args.disable_groupbyseed:
        results = group_mnist_results_by_seed(results)
    for score in SCORES:
        for population, is_mnist in (("non_mnist", False), ("mnist", True)):
            output_path = args.output_dir / f"max_activation__{population}__{score}.png"
            plot_score(results, score, output_path, is_mnist=is_mnist)
            print(output_path)


if __name__ == "__main__":
    main()
