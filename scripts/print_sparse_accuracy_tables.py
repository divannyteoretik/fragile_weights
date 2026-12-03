#!/usr/bin/env python3
"""Print tables summarizing sparse-intervention accuracy and perplexity.

The tables compare activation- and gradient-based MLP-DOWN methods and
parameter scopes. Checkpoints can be selected by minimum accuracy, maximum
held-out mean log-perplexity, or final iteration; accuracy and perplexity
tables report metrics at the same selected checkpoints. For tied minimum
accuracies, the
tables preserve both the earliest iteration and the iteration selected by
highest mean log-perplexity. By default, the tables are aggregated from the
iteration-level CSV files in assets/derived.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from fragile_weights.common.table_output import dataframe_to_latex
from scripts.result_tables import (
    build_activation_result_table,
    build_gradient_result_table,
    load_or_build_activation_result_table,
    load_or_build_gradient_result_table,
)
from scripts.table_output import render_markdown_table

GRAD_SCORES = ("abs_w", "abs_grad_x_w", "neg_grad_x_w")
SCOPES = (
    "mlp_down",
    "transformer_block_linear_no_bias",
    "transformer_block",
    "all",
)
RESNET_SCOPES = (
    "resnet_block_conv_no_bias",
    "linear_conv_no_bias",
    "all",
)
SCOPE_HEADERS = {
    "mlp_down": "MLP-DOWN",
    "transformer_block_linear_no_bias": "Block linear",
    "transformer_block": "All block parameters",
    "resnet_block_conv_no_bias": "Block convolution",
    "linear_conv_no_bias": "Linear/convolution",
    "all": "All parameters",
}
BASELINE_KEY = ("baseline", "baseline")
DEFAULT_GRAD_CACHE = Path("assets/derived/grad_based/sparse_experiments.csv.gz")
DEFAULT_ACT_CACHE = Path(
    "assets/derived/act_based/exp_03_breaking_models.csv.gz"
)


@dataclass(frozen=True)
class MinimumAccuracy:
    accuracy: float
    iteration: int
    perplexity_iteration: int | None = None


@dataclass(frozen=True)
class MaximumPerplexity:
    perplexity: float
    iteration: int


def model_display_name(model: str) -> str:
    return model.rstrip("/").rsplit("/", 1)[-1]


def minimum_accuracy(
    points: Iterable[tuple[int, float] | tuple[int, float, float | None]],
    *,
    selection: str = "accuracy",
) -> MinimumAccuracy:
    """Select an intervention checkpoint by accuracy or held-out perplexity.

    ``accuracy`` selects by ``(accuracy, iteration)`` and also records the
    highest-mean-log-perplexity checkpoint among exact accuracy ties.
    ``ppl`` selects the highest-mean-log-perplexity checkpoint across the
    complete trajectory, breaking exact ties by the later iteration, and
    returns the accuracy measured at that checkpoint. If no checkpoint has a
    usable perplexity value, ``ppl`` falls back to minimum accuracy; this is
    needed for modalities, such as image classification, without perplexity.
    ``last-iter`` selects the evaluated checkpoint with the largest iteration.
    """
    if selection not in {"accuracy", "ppl", "last-iter"}:
        raise ValueError(f"unknown minimum-selection mode: {selection!r}")
    usable: list[tuple[int, float, float | None]] = []
    for point in points:
        iteration, value = point[:2]
        mean_log_perplexity = point[2] if len(point) == 3 else None
        if iteration > 0:
            usable.append(
                (
                    int(iteration),
                    float(value),
                    None
                    if mean_log_perplexity is None
                    else float(mean_log_perplexity),
                )
            )
    if not usable:
        raise ValueError("result has no evaluated intervention iterations")

    if selection == "last-iter":
        iteration, accuracy, _ = max(usable, key=lambda item: item[0])
        return MinimumAccuracy(accuracy=accuracy, iteration=iteration)

    ppl_usable = [
        point
        for point in usable
        if point[2] is not None and not math.isnan(point[2])
    ]
    if selection == "ppl" and ppl_usable:
        iteration, accuracy, _ = max(
            ppl_usable,
            key=lambda item: (float(item[2]), item[0]),
        )
        return MinimumAccuracy(accuracy=accuracy, iteration=iteration)

    first_iteration, accuracy, _ = min(
        usable, key=lambda item: (item[1], item[0])
    )
    tied = [point for point in usable if point[1] == accuracy]
    if all(
        mean_log_perplexity is not None
        and not math.isnan(mean_log_perplexity)
        for _, _, mean_log_perplexity in tied
    ):
        perplexity_iteration, _, _ = min(
            tied,
            key=lambda item: (-float(item[2]), item[0]),
        )
    else:
        perplexity_iteration = None

    return MinimumAccuracy(
        accuracy=accuracy,
        iteration=first_iteration,
        perplexity_iteration=perplexity_iteration,
    )


def _mean_log_perplexity(row: pd.Series, columns: Iterable[str]) -> float | None:
    logs: list[float] = []
    for column in columns:
        try:
            perplexity = float(row[column])
        except (TypeError, ValueError):
            continue
        if not math.isnan(perplexity) and perplexity > 0:
            logs.append(math.log(perplexity))
    return sum(logs) / len(logs) if logs else None


def maximum_perplexity(
    points: Iterable[tuple[int, float]],
) -> MaximumPerplexity:
    """Return the highest value, breaking ties by the earliest iteration."""
    usable = [
        (int(iteration), float(value))
        for iteration, value in points
        if iteration > 0
    ]
    if not usable:
        raise ValueError("result has no evaluated intervention iterations")
    iteration, perplexity = max(usable, key=lambda item: (item[1], -item[0]))
    return MaximumPerplexity(perplexity=perplexity, iteration=iteration)


def perplexity_at_iteration(
    points: Iterable[tuple[int, float]], iteration: int
) -> MaximumPerplexity:
    """Return perplexity at a previously selected checkpoint iteration."""
    matches = [
        float(value)
        for point_iteration, value in points
        if point_iteration == iteration
    ]
    if len(matches) != 1:
        raise ValueError(
            f"expected one perplexity value at iteration {iteration}; "
            f"found {len(matches)}"
        )
    return MaximumPerplexity(perplexity=matches[0], iteration=iteration)


def _insert_unique(
    results: dict[tuple[str, ...], Any],
    key: tuple[str, ...],
    value: Any,
    path: Path,
) -> None:
    if key in results:
        raise ValueError(
            f"multiple result files match {key!r}; remove the duplicate or pass "
            f"a directory containing one launch per condition (latest: {path})"
        )
    results[key] = value


def gradient_results_from_table(
    frame: pd.DataFrame,
    *,
    metric: str,
    model_types: Iterable[str],
    scopes: Iterable[str],
    calib_samples: int,
    min_selection: str = "accuracy",
    selected_checkpoints: Mapping[tuple[str, str, str], MinimumAccuracy] | None = None,
) -> dict[tuple[str, str, str], MinimumAccuracy | MaximumPerplexity]:
    metric_column = metric
    required = {
        "source_path",
        "model",
        "model_type",
        "config.filter",
        "config.score",
        "config.datasets.calibration.n_samples",
        "iteration",
        metric_column,
    }
    missing_columns = required - set(frame.columns)
    if missing_columns:
        raise ValueError(
            f"gradient result table is missing columns: {sorted(missing_columns)}"
        )

    selected = frame.loc[
        frame["model_type"].isin(model_types)
        & frame["config.filter"].isin(scopes)
        & frame["config.score"].isin(GRAD_SCORES)
        & pd.to_numeric(
            frame["config.datasets.calibration.n_samples"], errors="coerce"
        ).eq(calib_samples)
        & frame[metric_column].notna()
    ]
    if "replay_randomize" in selected.columns:
        selected = selected.loc[selected["replay_randomize"].eq(False)]

    results: dict[
        tuple[str, str, str], MinimumAccuracy | MaximumPerplexity
    ] = {}
    for source_path, launch in selected.groupby("source_path", sort=False):
        first = launch.iloc[0]
        iterations = pd.to_numeric(
            launch["iteration"], errors="raise"
        ).astype(int)
        values = pd.to_numeric(
            launch[metric_column], errors="raise"
        ).astype(float)
        if metric == "accuracy":
            perplexity_columns = [
                column
                for column in launch.columns
                if column.startswith("perplexity.")
            ]
            points = [
                (
                    int(iteration),
                    float(value),
                    _mean_log_perplexity(row, perplexity_columns),
                )
                for iteration, value, (_, row) in zip(
                    iterations, values, launch.iterrows(), strict=True
                )
            ]
        else:
            points = list(zip(iterations, values, strict=True))
        intervention_points = [point for point in points if point[0] > 0]
        if not intervention_points:
            continue
        model = model_display_name(str(first["model"]))
        scope = str(first["config.filter"])
        score = str(first["config.score"])
        key = (model, scope, score)
        if metric == "accuracy":
            value = minimum_accuracy(
                intervention_points, selection=min_selection
            )
        elif selected_checkpoints is None:
            value = maximum_perplexity(intervention_points)
        else:
            value = perplexity_at_iteration(
                intervention_points, selected_checkpoints[key].iteration
            )
        _insert_unique(results, key, value, Path(source_path))

        if scope == "all" and score == "abs_grad_x_w":
            baseline_points = [point for point in points if point[0] == 0]
            if len(baseline_points) != 1:
                raise ValueError(
                    f"{source_path} must contain exactly one evaluated "
                    f"iteration-zero baseline; found {len(baseline_points)}"
                )
            iteration, baseline = baseline_points[0][:2]
            baseline_value = (
                MinimumAccuracy(baseline, iteration)
                if metric == "accuracy"
                else MaximumPerplexity(baseline, iteration)
            )
            _insert_unique(
                results,
                (model, *BASELINE_KEY),
                baseline_value,
                Path(source_path),
            )
    return results


def activation_results_from_table(
    frame: pd.DataFrame,
    *,
    metric: str,
    calib_samples: int,
    min_selection: str = "accuracy",
    selected_checkpoints: Mapping[tuple[str, str], MinimumAccuracy] | None = None,
) -> dict[tuple[str, str], MinimumAccuracy | MaximumPerplexity]:
    required = {"source_path", "model", "iteration", metric}
    missing_columns = required - set(frame.columns)
    if missing_columns:
        raise ValueError(
            f"activation result table is missing columns: {sorted(missing_columns)}"
        )

    method_column = (
        "param_name.get_weights_fn"
        if "param_name.get_weights_fn" in frame.columns
        else "param.get_weights_fn"
    )
    calib_column = (
        "param.calib_samples"
        if "param.calib_samples" in frame.columns
        else "param_name.calib_samples"
    )
    selected = frame.loc[
        frame[method_column].isin(("mwi", "swi"))
        & pd.to_numeric(frame[calib_column], errors="coerce").eq(calib_samples)
        & frame[metric].notna()
    ]
    if "randomized" in selected.columns:
        selected = selected.loc[selected["randomized"].eq(False)]

    results: dict[tuple[str, str], MinimumAccuracy | MaximumPerplexity] = {}
    for source_path, launch in selected.groupby("source_path", sort=False):
        first = launch.iloc[0]
        iterations = pd.to_numeric(
            launch["iteration"], errors="raise"
        ).astype(int)
        values = pd.to_numeric(launch[metric], errors="raise").astype(float)
        if metric == "accuracy":
            perplexity_columns = [
                column
                for column in launch.columns
                if column.startswith("perplexity.")
            ]
            points = [
                (
                    int(iteration),
                    float(value),
                    _mean_log_perplexity(row, perplexity_columns),
                )
                for iteration, value, (_, row) in zip(
                    iterations, values, launch.iterrows(), strict=True
                )
            ]
        else:
            points = list(zip(iterations, values, strict=True))
        intervention_points = [point for point in points if point[0] > 0]
        if not intervention_points:
            continue
        key = (
            model_display_name(str(first["model"])),
            str(first[method_column]),
        )
        if metric == "accuracy":
            value = minimum_accuracy(
                intervention_points, selection=min_selection
            )
        elif selected_checkpoints is None:
            value = maximum_perplexity(intervention_points)
        else:
            value = perplexity_at_iteration(
                intervention_points, selected_checkpoints[key].iteration
            )
        _insert_unique(results, key, value, Path(source_path))
    return results


def format_cell(
    value: MinimumAccuracy | None,
    *,
    show_iteration: bool = True,
) -> str:
    if value is None:
        return "--"
    rendered = f"{value.accuracy:.3f}"
    if show_iteration:
        iterations = str(value.iteration)
        if (
            value.perplexity_iteration is not None
            and value.perplexity_iteration != value.iteration
        ):
            iterations += f"/{value.perplexity_iteration}"
        rendered += f" ({iterations})"
    return rendered


def format_accuracy_only(value: MinimumAccuracy | None) -> str:
    if value is None:
        return "--"
    return f"{value.accuracy:.2f}"


def format_initial(value: MinimumAccuracy | None) -> str:
    return "--" if value is None else f"{value.accuracy:.3f}"


def format_perplexity(perplexity: float) -> str:
    if abs(perplexity) >= 10_000:
        return f"{perplexity:.3e}"
    return f"{perplexity:.3f}"


def format_perplexity_cell(
    value: MaximumPerplexity | None,
    *,
    show_iteration: bool = True,
) -> str:
    if value is None:
        return "--"
    rendered = format_perplexity(value.perplexity)
    if show_iteration:
        rendered += f" ({value.iteration})"
    return rendered


def format_initial_perplexity(value: MaximumPerplexity | None) -> str:
    return "--" if value is None else format_perplexity(value.perplexity)


def mlp_down_table(
    activation: Mapping[tuple[str, str], MinimumAccuracy],
    gradient: Mapping[tuple[str, str, str], MinimumAccuracy],
    *,
    show_iterations: bool = True,
) -> pd.DataFrame:
    models = sorted(
        {model for model, _ in activation}
        | {model for model, scope, _ in gradient if scope == "mlp_down"},
        key=lambda model: model_display_name(model).lower(),
    )
    rows: list[dict[str, str]] = []
    for model in models:
        baseline = gradient.get((model, *BASELINE_KEY))
        swi = activation.get((model, "swi"))
        mwi = activation.get((model, "mwi"))
        weight_value = gradient.get((model, "mlp_down", "abs_w"))
        abs_value = gradient.get((model, "mlp_down", "abs_grad_x_w"))
        signed_value = gradient.get((model, "mlp_down", "neg_grad_x_w"))
        rows.append(
            {
                "model": model_display_name(model),
                "baseline": format_initial(baseline),
                "swi": format_cell(swi, show_iteration=show_iterations),
                "mwi": format_cell(mwi, show_iteration=show_iterations),
                "weight": format_cell(
                    weight_value, show_iteration=show_iterations
                ),
                "grad_abs": format_cell(
                    abs_value, show_iteration=show_iterations
                ),
                "grad_signed": format_cell(
                    signed_value, show_iteration=show_iterations
                ),
            }
        )
    return pd.DataFrame(
        rows,
        columns=(
            "model",
            "baseline",
            "swi",
            "mwi",
            "weight",
            "grad_abs",
            "grad_signed",
        ),
    )


def gradient_scope_table(
    gradient: Mapping[tuple[str, str, str], MinimumAccuracy],
    *,
    scopes: Iterable[str] = SCOPES,
) -> pd.DataFrame:
    """Build the scope comparison with checkpoint iterations for every score."""
    scopes = tuple(scopes)
    models = sorted(
        {model for model, scope, _ in gradient if scope in scopes},
        key=lambda model: model_display_name(model).lower(),
    )
    rows: list[dict[str, str]] = []
    for model in models:
        row = {
            "model": model_display_name(model),
            "baseline": format_accuracy_only(
                gradient.get((model, *BASELINE_KEY))
            ),
        }
        for scope in scopes:
            weight_value = gradient.get((model, scope, "abs_w"))
            abs_value = gradient.get((model, scope, "abs_grad_x_w"))
            signed_value = gradient.get((model, scope, "neg_grad_x_w"))
            row[scope] = " / ".join(
                (
                    format_cell(weight_value),
                    format_cell(abs_value),
                    format_cell(signed_value),
                )
            )
        rows.append(row)
    return pd.DataFrame(rows, columns=("model", "baseline", *scopes))


def mlp_down_perplexity_table(
    activation: Mapping[tuple[str, str], MaximumPerplexity],
    gradient: Mapping[tuple[str, str, str], MaximumPerplexity],
    *,
    show_iterations: bool = True,
) -> pd.DataFrame:
    models = sorted(
        {model for model, _ in activation}
        | {model for model, scope, _ in gradient if scope == "mlp_down"},
        key=lambda model: model_display_name(model).lower(),
    )
    rows: list[dict[str, str]] = []
    for model in models:
        swi = activation.get((model, "swi"))
        mwi = activation.get((model, "mwi"))
        weight_value = gradient.get((model, "mlp_down", "abs_w"))
        abs_value = gradient.get((model, "mlp_down", "abs_grad_x_w"))
        signed_value = gradient.get((model, "mlp_down", "neg_grad_x_w"))
        rows.append(
            {
                "model": model_display_name(model),
                "baseline": format_initial_perplexity(
                    gradient.get((model, *BASELINE_KEY))
                ),
                "swi": format_perplexity_cell(
                    swi, show_iteration=show_iterations
                ),
                "mwi": format_perplexity_cell(
                    mwi, show_iteration=show_iterations
                ),
                "weight": format_perplexity_cell(
                    weight_value, show_iteration=show_iterations
                ),
                "grad_abs": format_perplexity_cell(
                    abs_value, show_iteration=show_iterations
                ),
                "grad_signed": format_perplexity_cell(
                    signed_value, show_iteration=show_iterations
                ),
            }
        )
    return pd.DataFrame(
        rows,
        columns=(
            "model",
            "baseline",
            "swi",
            "mwi",
            "weight",
            "grad_abs",
            "grad_signed",
        ),
    )


def gradient_perplexity_scope_table(
    gradient: Mapping[tuple[str, str, str], MaximumPerplexity],
    *,
    scopes: Iterable[str] = SCOPES,
    show_iterations: bool = True,
) -> pd.DataFrame:
    scopes = tuple(scopes)
    models = sorted(
        {model for model, scope, _ in gradient if scope in scopes},
        key=lambda model: model_display_name(model).lower(),
    )
    rows: list[dict[str, str]] = []
    for model in models:
        row = {
            "model": model_display_name(model),
            "baseline": format_initial_perplexity(
                gradient.get((model, *BASELINE_KEY))
            ),
        }
        for scope in scopes:
            abs_value = gradient.get((model, scope, "abs_grad_x_w"))
            signed_value = gradient.get((model, scope, "neg_grad_x_w"))
            row[scope] = " / ".join(
                (
                    format_perplexity_cell(
                        abs_value, show_iteration=show_iterations
                    ),
                    format_perplexity_cell(
                        signed_value, show_iteration=show_iterations
                    ),
                )
            )
        rows.append(row)
    return pd.DataFrame(rows, columns=("model", "baseline", *scopes))


def vision_scope_table(
    vit_gradient: Mapping[tuple[str, str, str], MinimumAccuracy],
    resnet_gradient: Mapping[tuple[str, str, str], MinimumAccuracy],
    *,
    show_iterations: bool = True,
) -> pd.DataFrame:
    rows: list[dict[str, str]] = []
    for gradient, scopes in (
        (vit_gradient, SCOPES),
        (resnet_gradient, RESNET_SCOPES),
    ):
        models = sorted(
            {model for model, scope, _ in gradient if scope in scopes},
            key=lambda model: model_display_name(model).lower(),
        )
        for model in models:
            initial = format_initial(gradient.get((model, *BASELINE_KEY)))
            for scope in scopes:
                weight_value = gradient.get((model, scope, "abs_w"))
                abs_value = gradient.get((model, scope, "abs_grad_x_w"))
                signed_value = gradient.get((model, scope, "neg_grad_x_w"))
                rows.append(
                    {
                        "model": model_display_name(model),
                        "scope": SCOPE_HEADERS[scope],
                        "baseline": initial,
                        "weight": format_cell(
                            weight_value, show_iteration=show_iterations
                        ),
                        "grad_abs": format_cell(
                            abs_value, show_iteration=show_iterations
                        ),
                        "grad_signed": format_cell(
                            signed_value, show_iteration=show_iterations
                        ),
                    }
                )
    return pd.DataFrame(
        rows,
        columns=(
            "model",
            "scope",
            "baseline",
            "weight",
            "grad_abs",
            "grad_signed",
        ),
    )


def _markdown_cell(value: Any) -> str:
    return str(value).replace("\n", " ").replace("|", r"\|")


def dataframe_to_markdown(
    dataframe: pd.DataFrame,
    *,
    headers: tuple[str, ...],
    alignments: tuple[str, ...],
    title: str,
) -> str:
    """Render a data frame through the shared aligned-Markdown helper."""
    rows = [
        [_markdown_cell(value) for value in row]
        for row in dataframe.itertuples(index=False, name=None)
    ]
    markdown_alignments = tuple(
        {"l": "left", "r": "right", "c": "center"}[alignment]
        for alignment in alignments
    )
    table = render_markdown_table(
        headers,
        rows,
        alignments=markdown_alignments,
    )
    return f"### {title}\n\n{table}"


def render_tables(
    activation: Mapping[tuple[str, str], MinimumAccuracy],
    gradient: Mapping[tuple[str, str, str], MinimumAccuracy],
    vit_gradient: Mapping[tuple[str, str, str], MinimumAccuracy],
    resnet_gradient: Mapping[tuple[str, str, str], MinimumAccuracy],
    activation_perplexity: Mapping[tuple[str, str], MaximumPerplexity] | None = None,
    gradient_perplexity: Mapping[
        tuple[str, str, str], MaximumPerplexity
    ] | None = None,
    *,
    latex: bool = False,
    min_selection: str = "accuracy",
) -> str:
    show_iterations = min_selection != "last-iter"
    mlp = mlp_down_table(activation, gradient, show_iterations=True)
    scopes = gradient_scope_table(gradient)
    vision_scopes = vision_scope_table(
        vit_gradient, resnet_gradient, show_iterations=show_iterations
    )
    ppl_mlp = mlp_down_perplexity_table(
        activation_perplexity or {},
        gradient_perplexity or {},
        show_iterations=show_iterations,
    )
    ppl_scopes = gradient_perplexity_scope_table(
        gradient_perplexity or {}, show_iterations=show_iterations
    )
    if not latex:
        accuracy_note = {
            "accuracy": (
                "Accuracy-cell iterations are `earliest/highest-log-PPL` when "
                "the two tied-minimum selections differ."
            ),
            "ppl": (
                "Accuracy cells use the checkpoint with maximum held-out mean "
                "log-PPL; modalities without PPL fall back to minimum accuracy."
            ),
            "last-iter": (
                "Accuracy cells use the final evaluated intervention checkpoint."
            ),
        }[min_selection]
        accuracy_title = {
            "accuracy": "minimum accuracy",
            "ppl": "accuracy at max-PPL checkpoint",
            "last-iter": "accuracy at final checkpoint",
        }[min_selection]
        vision_accuracy_title = {
            "accuracy": "minimum accuracy",
            "ppl": "minimum accuracy (PPL unavailable)",
            "last-iter": "accuracy at final checkpoint",
        }[min_selection]
        checkpoint_title = {
            "accuracy": "minimum-accuracy checkpoint",
            "ppl": "max-PPL checkpoint",
            "last-iter": "final checkpoint",
        }[min_selection]
        return "\n\n".join(
            (
                accuracy_note,
                dataframe_to_markdown(
                    mlp,
                    headers=(
                        "Model",
                        "Initial",
                        "SWI",
                        "MWI",
                        "$|w_i|$",
                        "$|g_i \\cdot w_i|$",
                        "$-(g_i \\cdot w_i)$",
                    ),
                    alignments=("l", "r", "r", "r", "r", "r", "r"),
                    title=f"MLP-DOWN {accuracy_title}",
                ),
                dataframe_to_markdown(
                    scopes,
                    headers=(
                        "Model",
                        "Initial",
                        "MLP-DOWN",
                        "Block linear",
                        "All block parameters",
                        "All parameters",
                    ),
                    alignments=("l", "r", "r", "r", "r", "r"),
                    title=f"Gradient scope {accuracy_title}",
                ),
                dataframe_to_markdown(
                    ppl_mlp,
                    headers=(
                        "Model",
                        "Initial",
                        "SWI",
                        "MWI",
                        "$|w_i|$",
                        "$|g_i \\cdot w_i|$",
                        "$-(g_i \\cdot w_i)$",
                    ),
                    alignments=("l", "r", "r", "r", "r", "r", "r"),
                    title=f"MLP-DOWN perplexity at {checkpoint_title}",
                ),
                dataframe_to_markdown(
                    ppl_scopes,
                    headers=(
                        "Model",
                        "Initial",
                        "MLP-DOWN",
                        "Block linear",
                        "All block parameters",
                        "All parameters",
                    ),
                    alignments=("l", "r", "r", "r", "r", "r"),
                    title=f"Gradient scope perplexity at {checkpoint_title}",
                ),
                dataframe_to_markdown(
                    vision_scopes,
                    headers=(
                        "Model",
                        "Scope",
                        "Initial",
                        "$|w_i|$",
                        "$|g_i \\cdot w_i|$",
                        "$-(g_i \\cdot w_i)$",
                    ),
                    alignments=("l", "l", "r", "r", "r", "r"),
                    title=f"Vision scope {vision_accuracy_title}",
                ),
            )
        )

    if min_selection == "ppl":
        llm_accuracy_caption = (
            "Accuracy at the checkpoint selected by maximum held-out mean "
            "log-perplexity across the evaluation corpora"
        )
        accuracy_iteration_caption = (
            "Each cell reports accuracy followed by the selected iteration in "
            "parentheses. "
        )
        ppl_checkpoint_caption = (
            "the checkpoint selected by maximum held-out mean log-perplexity"
        )
        vision_accuracy_caption = "Minimum observed ImageNet accuracy"
        vision_iteration_caption = (
            "Image classification has no perplexity, so PPL checkpoint "
            "selection falls back to minimum accuracy. Intervention columns "
            "report the minimum accuracy and its earliest iteration in "
            "parentheses. "
        )
    elif min_selection == "last-iter":
        llm_accuracy_caption = "Mean accuracy at the final evaluated checkpoint"
        accuracy_iteration_caption = (
            "Each value reports accuracy followed by the final evaluated "
            "iteration in parentheses. "
        )
        ppl_checkpoint_caption = "the final evaluated checkpoint"
        vision_accuracy_caption = (
            "ImageNet accuracy at the final evaluated checkpoint"
        )
        vision_iteration_caption = (
            "Intervention columns report accuracy at the final evaluated "
            "checkpoint. "
        )
    else:
        llm_accuracy_caption = "Minimum observed mean accuracy"
        accuracy_iteration_caption = (
            "Each cell reports accuracy followed in parentheses by the earliest "
            "minimum iteration and, after a slash when different, the tied "
            "minimum selected by highest mean log-perplexity. "
        )
        ppl_checkpoint_caption = (
            "the checkpoint selected by minimum observed accuracy"
        )
        vision_accuracy_caption = "Minimum observed ImageNet accuracy"
        vision_iteration_caption = (
            "Intervention columns report the minimum accuracy and its earliest "
            "iteration in parentheses. "
        )

    scope_accuracy_caption = (
        "Mean accuracy after 50 interventions"
        if min_selection == "last-iter"
        else f"{llm_accuracy_caption} under parameter removal"
    )

    first = dataframe_to_latex(
        mlp,
        headers=(
            "Model",
            "Initial",
            "SWI",
            "MWI",
            "$|w_i|$",
            "$|g_i \\cdot w_i|$",
            "$-(g_i \\cdot w_i)$",
        ),
        alignments=("l", "r", "r", "r", "r", "r", "r"),
        raw_columns=(
            "baseline",
            "swi",
            "mwi",
            "weight",
            "grad_abs",
            "grad_signed",
        ),
        escape_headers=False,
        caption=(
            f"{llm_accuracy_caption} for MLP-DOWN interventions. Initial "
            "accuracy is the common accuracy of the unmodified model, reported "
            "from the all-parameter $|g_i \\cdot w_i|$ launch. "
            f"{accuracy_iteration_caption}MWI removes a complete row per iteration; "
            "the other methods remove one scalar parameter."
        ),
        label="tab:sparse-mlp-down-min-accuracy",
    )
    second = dataframe_to_latex(
        scopes,
        headers=(
            "Model",
            "Initial",
            "MLP-DOWN",
            "Block linear",
            "All block parameters",
            "All parameters",
        ),
        alignments=("l", "r", "r", "r", "r", "r"),
        raw_columns=("baseline", *SCOPES),
        caption=(
            f"{scope_accuracy_caption}. Initial "
            "accuracy is the common accuracy of the unmodified model, reported "
            "from the all-parameter $|g_i \\cdot w_i|$ launch. Each intervention "
            "cell reports $|w_i|$ / $|g_i \\cdot w_i|$ / "
            "$-(g_i \\cdot w_i)$ selection. "
            f"{accuracy_iteration_caption}"
        ),
        label="tab:sparse-gradient-scope-min-accuracy",
    )
    third = dataframe_to_latex(
        ppl_mlp,
        headers=(
            "Model",
            "Initial",
            "SWI",
            "MWI",
            "$|w_i|$",
            "$|g_i \\cdot w_i|$",
            "$-(g_i \\cdot w_i)$",
        ),
        alignments=("l", "r", "r", "r", "r", "r", "r"),
        raw_columns=(
            "baseline",
            "swi",
            "mwi",
            "weight",
            "grad_abs",
            "grad_signed",
        ),
        escape_headers=False,
        caption=(
            f"Mean perplexity at {ppl_checkpoint_caption} for MLP-DOWN "
            "interventions. Initial perplexity is the common perplexity of the "
            "unmodified model, reported from the all-parameter "
            "$|g_i \\cdot w_i|$ launch. Each cell reports perplexity followed "
            "by the same selected iteration as the corresponding accuracy "
            "table. MWI removes a complete row per iteration; the other methods "
            "remove one scalar parameter."
        ),
        label="tab:sparse-mlp-down-max-perplexity",
    )
    fourth = dataframe_to_latex(
        ppl_scopes,
        headers=(
            "Model",
            "Initial",
            "MLP-DOWN",
            "Block linear",
            "All block parameters",
            "All parameters",
        ),
        alignments=("l", "r", "r", "r", "r", "r"),
        raw_columns=("baseline", *SCOPES),
        caption=(
            f"Mean perplexity at {ppl_checkpoint_caption} under gradient-based "
            "parameter removal. Initial perplexity is the common perplexity of "
            "the unmodified model, reported from the all-parameter "
            "$|g_i \\cdot w_i|$ launch. Each intervention cell reports "
            "$|g_i \\cdot w_i|$ / $-(g_i \\cdot w_i)$ selection at the same "
            "selected iteration as the corresponding accuracy table."
        ),
        label="tab:sparse-gradient-scope-max-perplexity",
    )
    fifth = dataframe_to_latex(
        vision_scopes,
        headers=(
            "Model",
            "Scope",
            "Initial",
            "$|w_i|$",
            "$|g_i \\cdot w_i|$",
            "$-(g_i \\cdot w_i)$",
        ),
        alignments=("l", "l", "r", "r", "r", "r"),
        raw_columns=("baseline", "weight", "grad_abs", "grad_signed"),
        escape_headers=False,
        caption=(
            f"{vision_accuracy_caption} under score-based parameter removal. "
            "Initial accuracy is the common accuracy of the unmodified model, "
            "reported from the all-parameter $|g_i \\cdot w_i|$ launch. "
            f"{vision_iteration_caption}"
        ),
        label=(
            "tab:sparse-vision-scope-final-accuracy"
            if min_selection == "last-iter"
            else "tab:sparse-vision-scope-min-accuracy"
        ),
    )
    return "\n\n".join(
        (
            first,
            second,
            third,
            fourth,
            fifth,
        )
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workers", type=int,
        help="parallel parsing workers (default: CPU count; use 1 for sequential parsing)",
    )
    parser.add_argument(
        "--grad-dir",
        type=Path,
        default=Path("results/grad_based/sparse_experiments"),
    )
    parser.add_argument(
        "--act-dir",
        type=Path,
        default=Path("results/act_based/exp_03_breaking_models"),
    )
    parser.add_argument(
        "--calib-samples",
        type=int,
        default=8,
        help="include launches with this calibration-set size (default: 8)",
    )
    parser.add_argument(
        "--llm-acc-selection",
        dest="min_selection",
        choices=("accuracy", "ppl", "last-iter"),
        default="accuracy",
        help=(
            "select accuracy-table checkpoints by minimum accuracy, maximum "
            "held-out mean log-perplexity, or final iteration "
            "(default: accuracy)"
        ),
    )
    parser.add_argument(
        "--grad-cache",
        type=Path,
        default=DEFAULT_GRAD_CACHE,
        help=f"gradient iteration cache (default: {DEFAULT_GRAD_CACHE})",
    )
    parser.add_argument(
        "--act-cache",
        type=Path,
        default=DEFAULT_ACT_CACHE,
        help=f"activation iteration cache (default: {DEFAULT_ACT_CACHE})",
    )
    parser.add_argument(
        "--rebuild-cache",
        action="store_true",
        help="reparse all raw result files and replace the derived caches",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="parse raw result files without reading or writing derived caches",
    )
    parser.add_argument(
        "--latex",
        action="store_true",
        help="render paper-ready LaTeX instead of aligned Markdown",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="write the tables to this file instead of standard output",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.no_cache and args.rebuild_cache:
        raise ValueError("--rebuild-cache cannot be used with --no-cache")

    grad_paths = sorted(args.grad_dir.rglob("*.json.zst")) + sorted(
        args.grad_dir.rglob("*.json")
    )
    act_paths = sorted(
        path
        for path in args.act_dir.glob("*")
        if path.is_file() and path.name.endswith((".lz4", ".msgpack"))
    )
    if args.no_cache:
        if not grad_paths or not act_paths:
            raise FileNotFoundError(
                "--no-cache requires raw gradient and activation result files"
            )
        gradient_table = build_gradient_result_table(grad_paths, workers=args.workers)
        activation_table = build_activation_result_table(act_paths, workers=args.workers)
    else:
        gradient_table = load_or_build_gradient_result_table(
            grad_paths, args.grad_cache, rebuild=args.rebuild_cache, workers=args.workers
        )
        activation_table = load_or_build_activation_result_table(
            act_paths, args.act_cache, rebuild=args.rebuild_cache, workers=args.workers
        )

    gradient = gradient_results_from_table(
        gradient_table,
        metric="accuracy",
        model_types=("llm",),
        scopes=SCOPES,
        calib_samples=args.calib_samples,
        min_selection=args.min_selection,
    )
    gradient_perplexity = gradient_results_from_table(
        gradient_table,
        metric="perplexity",
        model_types=("llm",),
        scopes=SCOPES,
        calib_samples=args.calib_samples,
        selected_checkpoints=gradient,
    )
    vit_gradient = gradient_results_from_table(
        gradient_table,
        metric="accuracy",
        model_types=("vit",),
        scopes=SCOPES,
        calib_samples=args.calib_samples,
        min_selection=args.min_selection,
    )
    resnet_gradient = gradient_results_from_table(
        gradient_table,
        metric="accuracy",
        model_types=("resnet",),
        scopes=RESNET_SCOPES,
        calib_samples=args.calib_samples,
        min_selection=args.min_selection,
    )
    activation = activation_results_from_table(
        activation_table,
        metric="accuracy",
        calib_samples=args.calib_samples,
        min_selection=args.min_selection,
    )
    activation_perplexity = activation_results_from_table(
        activation_table,
        metric="perplexity",
        calib_samples=args.calib_samples,
        selected_checkpoints=activation,
    )
    rendered = render_tables(
        activation,
        gradient,
        vit_gradient,
        resnet_gradient,
        activation_perplexity,
        gradient_perplexity,
        latex=args.latex,
        min_selection=args.min_selection,
    ) + "\n"
    if args.output is None:
        sys.stdout.write(rendered)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)


if __name__ == "__main__":
    main()
