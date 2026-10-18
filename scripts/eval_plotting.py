"""Shared plotting helpers for removed-weights evaluation results."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

matplotlib.use("Agg")
matplotlib.rcParams.update(
    {
        "pgf.texsystem": "pdflatex",
        "pgf.rcfonts": False,
    }
)

ConfigFilter = tuple[str, Any]

MODEL_FAMILY_COLORS = {
    "llama2": "orange",
    "llama3": "blue",
    "mistral": "lightgreen",
    "phi": "yellow",
    "gemma2": "purple",
}


def parse_filter(value: str) -> ConfigFilter:
    """Parse a KEY=VALUE filter, using JSON types where possible."""
    key, separator, raw_value = value.partition("=")
    if not separator or not key or not raw_value:
        raise argparse.ArgumentTypeError("filters must have the form KEY=VALUE")
    try:
        expected = json.loads(raw_value)
    except json.JSONDecodeError:
        expected = raw_value
    return key, expected


def mean_numbers(values: Mapping[str, Any], *, label: str) -> float:
    numbers = [float(value) for value in values.values() if value is not None]
    if not numbers:
        raise ValueError(f"{label} contains no numeric values")
    return sum(numbers) / len(numbers)


def task_value(values: Mapping[str, Any], task: str | None, *, label: str) -> float:
    """Return one named task value, or the mean across tasks."""
    if task is None:
        return mean_numbers(values, label=label)
    try:
        return float(values[task])
    except KeyError as error:
        raise ValueError(
            f"{label} task {task!r} not found; available tasks: {sorted(values)}"
        ) from error


def make_relative(data: pd.DataFrame) -> pd.DataFrame:
    """Divide each launch's values by its value at iteration zero."""
    baselines = (
        data.loc[data["iteration"].eq(0)].groupby("path", sort=False)["value"].first()
    )
    missing = data.loc[~data["path"].isin(baselines.index), "path"].unique()
    if len(missing):
        raise ValueError(
            f"result files have no iteration-zero value: {sorted(map(str, missing))}"
        )
    zero = baselines[baselines.eq(0)]
    if not zero.empty:
        raise ValueError(
            "cannot compute relative values with a zero iteration-zero value: "
            f"{sorted(map(str, zero.index))}"
        )

    relative = data.copy()
    relative["value"] = relative["value"] / relative["path"].map(baselines)
    return relative


def add_filter_args(parser: argparse.ArgumentParser, help_text: str) -> None:
    """Add the repeatable KEY=VALUE filter option."""
    parser.add_argument(
        "--filter",
        dest="filters",
        type=parse_filter,
        nargs="+",
        action="extend",
        default=[],
        metavar="KEY=VALUE",
        help=help_text,
    )


def add_plot_output_args(
    parser: argparse.ArgumentParser,
    default: str,
    *,
    include_ylimit: bool = True,
) -> None:
    """Add options shared by the plotting scripts."""
    if include_ylimit:
        parser.add_argument(
            "--ylimit",
            type=float,
            nargs=2,
            metavar=("MIN", "MAX"),
            help="set the y-axis limits",
        )
    parser.add_argument("--output", type=Path, default=Path(default))
    parser.add_argument(
        "--add-pgf",
        action="store_true",
        help="also write the plot as a PGF file",
    )


def save_figure(figure: Any, output: Path, *, add_pgf: bool) -> None:
    """Save, close, and report a PNG and optional PGF figure."""
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200, bbox_inches="tight")
    if add_pgf:
        figure.savefig(output.with_suffix(".pgf"), bbox_inches="tight")
    plt.close(figure)
    print(output)
    if add_pgf:
        print(output.with_suffix(".pgf"))


def model_family(model: str) -> str:
    """Return the model family used to assign plot colors."""
    name = Path(model).name.lower()
    if "llama-2" in name:
        return "llama2"
    if "llama-3" in name:
        return "llama3"
    if "mistral" in name or "mixtral" in name:
        return "mistral"
    if "phi" in name:
        return "phi"
    if "gemma-2" in name:
        return "gemma2"
    return name


def family_palette(data: pd.DataFrame) -> dict[str, Any]:
    """Build a palette with fixed colors for known model families."""
    families = list(data["model_family"].drop_duplicates())
    palette: dict[str, Any] = {
        family: MODEL_FAMILY_COLORS[family]
        for family in families
        if family in MODEL_FAMILY_COLORS
    }
    unknown = sorted(set(families) - MODEL_FAMILY_COLORS.keys())
    palette.update(zip(unknown, sns.color_palette("colorblind", len(unknown))))
    return palette


def plot_removed_vs_eval(
    data: pd.DataFrame,
    *,
    metric_label: str,
    output: Path,
    log_scale: bool = False,
    group_by_seed: bool = False,
    llm_accuracy: bool = False,
    ylimit: tuple[float, float] | None = None,
    add_pgf: bool = False,
) -> None:
    """Plot cumulative removed weights against an evaluation metric."""
    sns.set_theme(style="whitegrid")
    data = data.sort_values("launch", kind="stable")
    family_colors = family_palette(data)
    launch_colors = {
        row.launch: family_colors[row.model_family]
        for row in data[["launch", "model_family"]]
        .drop_duplicates()
        .itertuples(index=False)
    }

    figure, axis = plt.subplots(figsize=(10, 6))
    if group_by_seed:
        if data["seed"].isna().any():
            missing = sorted(
                str(path) for path in data.loc[data["seed"].isna(), "path"].unique()
            )
            raise ValueError(f"result files have no seed: {missing}")
        # Collapse accidental duplicate observations within each seed first, so
        # every seed contributes equally to the cross-seed summary.
        per_seed = data.groupby(
            ["launch", "model_family", "seed", "removed_weights"],
            as_index=False,
            dropna=False,
        )["value"].mean()
        summary = per_seed.groupby(
            ["launch", "model_family", "removed_weights"], as_index=False
        )["value"].agg(mean="mean", minimum="min", maximum="max")
        for (launch, family), launch_data in summary.groupby(
            ["launch", "model_family"], sort=False
        ):
            launch_data = launch_data.sort_values("removed_weights")
            (line,) = axis.plot(
                launch_data["removed_weights"],
                launch_data["mean"],
                color=family_colors[family],
                marker="o",
                markeredgecolor="black",
                markeredgewidth=0.5,
                label=launch,
            )
            axis.fill_between(
                launch_data["removed_weights"],
                launch_data["minimum"],
                launch_data["maximum"],
                color=line.get_color(),
                alpha=0.2,
            )
    else:
        sns.lineplot(
            data=data,
            x="removed_weights",
            y="value",
            hue="launch",
            palette=launch_colors,
            style="launch",
            markers=True,
            dashes=False,
            markeredgecolor="black",
            markeredgewidth=0.8,
            sort=False,
            ax=axis,
        )

    axis.set_xlabel("Cumulative removed weights")
    axis.set_ylabel(metric_label)
    # axis.set_title(f"Removed weights vs. {metric_label.lower()}")
    if log_scale and (data["value"] > 0).all():
        axis.set_yscale("log")
    if ylimit is not None:
        axis.set_ylim(*ylimit)
    elif llm_accuracy:
        axis.set_ylim(0.25, 0.85)
    axis.legend(title="Launch", bbox_to_anchor=(1.02, 1), loc="upper left")
    figure.tight_layout()

    save_figure(figure, output, add_pgf=add_pgf)
