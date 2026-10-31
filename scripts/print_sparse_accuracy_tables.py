#!/usr/bin/env python3
"""Print tables summarizing sparse-intervention accuracy and perplexity.

The tables compare activation- and gradient-based MLP-DOWN methods and
parameter scopes. Intervention cells contain the most damaging observed value
(minimum accuracy or maximum perplexity) and its first iteration. By default,
the tables are aggregated from the iteration-level CSV files in assets/derived.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from fragile_weights.common.table_output import dataframe_to_latex
if __package__:
    from scripts.result_tables import (
        build_activation_result_table,
        build_gradient_result_table,
        load_or_build_activation_result_table,
        load_or_build_gradient_result_table,
    )
    from scripts.table_output import render_markdown_table
else:
    from result_tables import (
        build_activation_result_table,
        build_gradient_result_table,
        load_or_build_activation_result_table,
        load_or_build_gradient_result_table,
    )
    from table_output import render_markdown_table

GRAD_SCORES = ("abs_grad_x_w", "neg_grad_x_w")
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
RANDOM_CHOICE_BASELINE = 0.4
BASELINE_KEY = ("baseline", "baseline")
DEFAULT_GRAD_CACHE = Path("assets/derived/grad_based/sparse_experiments.csv.gz")
DEFAULT_ACT_CACHE = Path(
    "assets/derived/act_based/exp_03_breaking_models.csv.gz"
)


@dataclass(frozen=True)
class MinimumAccuracy:
    accuracy: float
    iteration: int


@dataclass(frozen=True)
class MaximumPerplexity:
    perplexity: float
    iteration: int


def model_display_name(model: str) -> str:
    return model.rstrip("/").rsplit("/", 1)[-1]


def minimum_accuracy(points: Iterable[tuple[int, float]]) -> MinimumAccuracy:
    """Return the lowest value, breaking ties by the earliest iteration."""
    usable = [
        (int(iteration), float(value))
        for iteration, value in points
        if iteration > 0
    ]
    if not usable:
        raise ValueError("result has no evaluated intervention iterations")
    iteration, accuracy = min(usable, key=lambda item: (item[1], item[0]))
    return MinimumAccuracy(accuracy=accuracy, iteration=iteration)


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
) -> dict[tuple[str, str, str], MinimumAccuracy | MaximumPerplexity]:
    metric_column = metric
    required = {
        "source_path",
        "model",
        "model_type",
        "config.filter",
        "config.score",
        "config.calib_samples",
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
        & pd.to_numeric(frame["config.calib_samples"], errors="coerce").eq(
            calib_samples
        )
        & frame[metric_column].notna()
    ]
    if "replay_randomize" in selected.columns:
        selected = selected.loc[selected["replay_randomize"].eq(False)]

    results: dict[
        tuple[str, str, str], MinimumAccuracy | MaximumPerplexity
    ] = {}
    for source_path, launch in selected.groupby("source_path", sort=False):
        first = launch.iloc[0]
        points = list(
            zip(
                pd.to_numeric(launch["iteration"], errors="raise").astype(int),
                pd.to_numeric(launch[metric_column], errors="raise").astype(float),
                strict=True,
            )
        )
        intervention_points = [point for point in points if point[0] > 0]
        if not intervention_points:
            continue
        value = (
            minimum_accuracy(intervention_points)
            if metric == "accuracy"
            else maximum_perplexity(intervention_points)
        )
        model = model_display_name(str(first["model"]))
        scope = str(first["config.filter"])
        score = str(first["config.score"])
        _insert_unique(results, (model, scope, score), value, Path(source_path))

        if scope == "all" and score == "abs_grad_x_w":
            baseline_points = [point for point in points if point[0] == 0]
            if len(baseline_points) != 1:
                raise ValueError(
                    f"{source_path} must contain exactly one evaluated "
                    f"iteration-zero baseline; found {len(baseline_points)}"
                )
            iteration, baseline = baseline_points[0]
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
    frame: pd.DataFrame, *, metric: str, calib_samples: int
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
        points = list(
            zip(
                pd.to_numeric(launch["iteration"], errors="raise").astype(int),
                pd.to_numeric(launch[metric], errors="raise").astype(float),
                strict=True,
            )
        )
        intervention_points = [point for point in points if point[0] > 0]
        if not intervention_points:
            continue
        value = (
            minimum_accuracy(intervention_points)
            if metric == "accuracy"
            else maximum_perplexity(intervention_points)
        )
        key = (
            model_display_name(str(first["model"])),
            str(first[method_column]),
        )
        _insert_unique(results, key, value, Path(source_path))
    return results


def format_cell(value: MinimumAccuracy | None, *, bold: bool = False) -> str:
    if value is None:
        return "--"
    rendered = f"{value.accuracy:.3f} ({value.iteration})"
    return rf"\textbf{{{rendered}}}" if bold else rendered


def format_initial(value: MinimumAccuracy | None) -> str:
    return "--" if value is None else f"{value.accuracy:.3f}"


def format_perplexity(perplexity: float) -> str:
    if abs(perplexity) >= 10_000:
        return f"{perplexity:.3e}"
    return f"{perplexity:.3f}"


def format_perplexity_cell(
    value: MaximumPerplexity | None, *, bold: bool = False
) -> str:
    if value is None:
        return "--"
    rendered = f"{format_perplexity(value.perplexity)} ({value.iteration})"
    return rf"\textbf{{{rendered}}}" if bold else rendered


def format_initial_perplexity(value: MaximumPerplexity | None) -> str:
    return "--" if value is None else format_perplexity(value.perplexity)


def beats_other_family(
    candidate: MinimumAccuracy | None,
    references: Iterable[MinimumAccuracy | None],
    *,
    random_choice_baseline: float = RANDOM_CHOICE_BASELINE,
) -> bool:
    """Return whether a result beats every non-broken result in another family."""
    values = list(references)
    if candidate is None or not values or any(value is None for value in values):
        return False
    reference_minimum = min(value.accuracy for value in values if value is not None)
    return (
        candidate.accuracy < reference_minimum
        and reference_minimum > random_choice_baseline
    )


def mlp_down_table(
    activation: Mapping[tuple[str, str], MinimumAccuracy],
    gradient: Mapping[tuple[str, str, str], MinimumAccuracy],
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
        abs_value = gradient.get((model, "mlp_down", "abs_grad_x_w"))
        signed_value = gradient.get((model, "mlp_down", "neg_grad_x_w"))
        gradient_values = (abs_value, signed_value)
        rows.append(
            {
                "model": model_display_name(model),
                "baseline": format_initial(baseline),
                "swi": format_cell(
                    swi,
                    bold=beats_other_family(swi, gradient_values),
                ),
                "mwi": format_cell(
                    mwi,
                    bold=beats_other_family(mwi, gradient_values),
                ),
                "grad_abs": format_cell(abs_value),
                "grad_signed": format_cell(signed_value),
            }
        )
    return pd.DataFrame(
        rows,
        columns=(
            "model",
            "baseline",
            "swi",
            "mwi",
            "grad_abs",
            "grad_signed",
        ),
    )


def gradient_scope_table(
    gradient: Mapping[tuple[str, str, str], MinimumAccuracy],
    *,
    scopes: Iterable[str] = SCOPES,
    random_choice_baseline: float = RANDOM_CHOICE_BASELINE,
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
            "baseline": format_initial(gradient.get((model, *BASELINE_KEY))),
        }
        for scope in scopes:
            abs_value = gradient.get((model, scope, "abs_grad_x_w"))
            signed_value = gradient.get((model, scope, "neg_grad_x_w"))
            abs_cell = format_cell(
                abs_value,
                bold=beats_other_family(
                    abs_value,
                    (signed_value,),
                    random_choice_baseline=random_choice_baseline,
                ),
            )
            signed_cell = format_cell(signed_value)
            row[scope] = f"{abs_cell} / {signed_cell}"
        rows.append(row)
    return pd.DataFrame(rows, columns=("model", "baseline", *scopes))


def perplexity_beats(
    candidate: MaximumPerplexity | None,
    references: Iterable[MaximumPerplexity | None],
) -> bool:
    values = list(references)
    return (
        candidate is not None
        and bool(values)
        and all(value is not None for value in values)
        and candidate.perplexity
        > max(value.perplexity for value in values if value is not None)
    )


def mlp_down_perplexity_table(
    activation: Mapping[tuple[str, str], MaximumPerplexity],
    gradient: Mapping[tuple[str, str, str], MaximumPerplexity],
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
        abs_value = gradient.get((model, "mlp_down", "abs_grad_x_w"))
        signed_value = gradient.get((model, "mlp_down", "neg_grad_x_w"))
        gradient_values = (abs_value, signed_value)
        rows.append(
            {
                "model": model_display_name(model),
                "baseline": format_initial_perplexity(
                    gradient.get((model, *BASELINE_KEY))
                ),
                "swi": format_perplexity_cell(
                    swi, bold=perplexity_beats(swi, gradient_values)
                ),
                "mwi": format_perplexity_cell(
                    mwi, bold=perplexity_beats(mwi, gradient_values)
                ),
                "grad_abs": format_perplexity_cell(abs_value),
                "grad_signed": format_perplexity_cell(signed_value),
            }
        )
    return pd.DataFrame(
        rows,
        columns=("model", "baseline", "swi", "mwi", "grad_abs", "grad_signed"),
    )


def gradient_perplexity_scope_table(
    gradient: Mapping[tuple[str, str, str], MaximumPerplexity],
    *,
    scopes: Iterable[str] = SCOPES,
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
                        abs_value,
                        bold=perplexity_beats(abs_value, (signed_value,)),
                    ),
                    format_perplexity_cell(signed_value),
                )
            )
        rows.append(row)
    return pd.DataFrame(rows, columns=("model", "baseline", *scopes))


def vision_scope_table(
    vit_gradient: Mapping[tuple[str, str, str], MinimumAccuracy],
    resnet_gradient: Mapping[tuple[str, str, str], MinimumAccuracy],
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
                abs_value = gradient.get((model, scope, "abs_grad_x_w"))
                signed_value = gradient.get((model, scope, "neg_grad_x_w"))
                rows.append(
                    {
                        "model": model_display_name(model),
                        "scope": SCOPE_HEADERS[scope],
                        "baseline": initial,
                        "grad_abs": format_cell(
                            abs_value,
                            bold=beats_other_family(
                                abs_value,
                                (signed_value,),
                                random_choice_baseline=0.001,
                            ),
                        ),
                        "grad_signed": format_cell(signed_value),
                    }
                )
    return pd.DataFrame(
        rows,
        columns=("model", "scope", "baseline", "grad_abs", "grad_signed"),
    )


def _markdown_cell(value: Any) -> str:
    rendered = str(value).replace("\n", " ").replace("|", r"\|")
    return re.sub(r"\\textbf\{([^{}]*)\}", r"**\1**", rendered)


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
) -> str:
    mlp = mlp_down_table(activation, gradient)
    scopes = gradient_scope_table(gradient)
    vision_scopes = vision_scope_table(vit_gradient, resnet_gradient)
    ppl_mlp = mlp_down_perplexity_table(
        activation_perplexity or {}, gradient_perplexity or {}
    )
    ppl_scopes = gradient_perplexity_scope_table(gradient_perplexity or {})
    if not latex:
        return "\n\n".join(
            (
                dataframe_to_markdown(
                    mlp,
                    headers=(
                        "Model",
                        "Initial",
                        "SWI",
                        "MWI",
                        "$|g_i \\cdot w_i|$",
                        "$-(g_i \\cdot w_i)$",
                    ),
                    alignments=("l", "r", "r", "r", "r", "r"),
                    title="MLP-DOWN minimum accuracy",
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
                    title="Gradient scope minimum accuracy",
                ),
                dataframe_to_markdown(
                    ppl_mlp,
                    headers=(
                        "Model",
                        "Initial",
                        "SWI",
                        "MWI",
                        "$|g_i \\cdot w_i|$",
                        "$-(g_i \\cdot w_i)$",
                    ),
                    alignments=("l", "r", "r", "r", "r", "r"),
                    title="MLP-DOWN maximum perplexity",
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
                    title="Gradient scope maximum perplexity",
                ),
                dataframe_to_markdown(
                    vision_scopes,
                    headers=(
                        "Model",
                        "Scope",
                        "Initial",
                        "$|g_i \\cdot w_i|$",
                        "$-(g_i \\cdot w_i)$",
                    ),
                    alignments=("l", "l", "r", "r", "r"),
                    title="Vision scope minimum accuracy",
                ),
            )
        )

    first = dataframe_to_latex(
        mlp,
        headers=(
            "Model",
            "Initial",
            "SWI",
            "MWI",
            "$|g_i \\cdot w_i|$",
            "$-(g_i \\cdot w_i)$",
        ),
        alignments=("l", "r", "r", "r", "r", "r"),
        raw_columns=("baseline", "swi", "mwi", "grad_abs", "grad_signed"),
        escape_headers=False,
        caption=(
            "Minimum observed mean accuracy for MLP-DOWN interventions. Initial "
            "accuracy is the common accuracy of the unmodified model, reported "
            "from the all-parameter $|g_i \\cdot w_i|$ launch. "
            "Each cell reports accuracy followed by the iteration of its first "
            "occurrence in parentheses. An activation-based value is bold when "
            "it is strictly lower than both gradient-based values, provided the "
            "best gradient-based value is above the approximate random-choice "
            "baseline of 0.4 (in other words, we don't compare values when both of "
            "them are less or equal to 0.4). MWI removes a complete row per iteration; "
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
            "Minimum observed mean accuracy under gradient-based parameter "
            "removal. Initial accuracy is the common accuracy of the unmodified "
            "model, reported from the all-parameter $|g_i \\cdot w_i|$ launch. "
            "Each intervention cell "
            "reports "
            "$|g_i \\cdot w_i|$ / "
            "$-(g_i \\cdot w_i)$ selection, with the iteration of the first "
            "minimum in parentheses. An absolute-score value is bold when it is "
            "strictly lower than the corresponding signed-score value and the "
            "signed-score value is above the approximate random-choice baseline "
            "of 0.4."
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
            "$|g_i \\cdot w_i|$",
            "$-(g_i \\cdot w_i)$",
        ),
        alignments=("l", "r", "r", "r", "r", "r"),
        raw_columns=("baseline", "swi", "mwi", "grad_abs", "grad_signed"),
        escape_headers=False,
        caption=(
            "Maximum observed mean perplexity for MLP-DOWN interventions. "
            "Initial perplexity is the common perplexity of the unmodified model, "
            "reported from the all-parameter $|g_i \\cdot w_i|$ launch. Each "
            "cell reports "
            "perplexity followed by the iteration of its first occurrence in "
            "parentheses. An activation-based value is bold when it is "
            "strictly higher than both gradient-based values. MWI removes a "
            "complete row per iteration; the other methods remove one scalar "
            "parameter."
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
            "Maximum observed mean perplexity under gradient-based parameter "
            "removal. Initial perplexity is the common perplexity of the "
            "unmodified model, reported from the all-parameter "
            "$|g_i \\cdot w_i|$ launch. Each intervention "
            "cell reports $|g_i \\cdot w_i|$ / $-(g_i \\cdot w_i)$ selection, "
            "with the iteration of the first maximum in parentheses. An "
            "absolute-score value is bold when it is strictly higher than the "
            "corresponding signed-score value."
        ),
        label="tab:sparse-gradient-scope-max-perplexity",
    )
    fifth = dataframe_to_latex(
        vision_scopes,
        headers=(
            "Model",
            "Scope",
            "Initial",
            "$|g_i \\cdot w_i|$",
            "$-(g_i \\cdot w_i)$",
        ),
        alignments=("l", "l", "r", "r", "r"),
        raw_columns=("baseline", "grad_abs", "grad_signed"),
        escape_headers=False,
        caption=(
            "Minimum observed ImageNet accuracy under gradient-based parameter "
            "removal. Initial accuracy is the common accuracy of the unmodified "
            "model, reported from the all-parameter $|g_i \\cdot w_i|$ launch. "
            "Intervention columns "
            "report the minimum accuracy, with the iteration of its first "
            "occurrence in parentheses. An absolute-score value is bold when it "
            "is strictly lower than the corresponding signed-score value and "
            "the signed-score value is above the random-choice accuracy of "
            "0.001."
        ),
        label="tab:sparse-vision-scope-min-accuracy",
    )
    return "\n\n".join((first, second, third, fourth, fifth))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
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
        gradient_table = build_gradient_result_table(grad_paths)
        activation_table = build_activation_result_table(act_paths)
    else:
        gradient_table = load_or_build_gradient_result_table(
            grad_paths, args.grad_cache, rebuild=args.rebuild_cache
        )
        activation_table = load_or_build_activation_result_table(
            act_paths, args.act_cache, rebuild=args.rebuild_cache
        )

    gradient = gradient_results_from_table(
        gradient_table,
        metric="accuracy",
        model_types=("llm",),
        scopes=SCOPES,
        calib_samples=args.calib_samples,
    )
    gradient_perplexity = gradient_results_from_table(
        gradient_table,
        metric="perplexity",
        model_types=("llm",),
        scopes=SCOPES,
        calib_samples=args.calib_samples,
    )
    vit_gradient = gradient_results_from_table(
        gradient_table,
        metric="accuracy",
        model_types=("vit",),
        scopes=SCOPES,
        calib_samples=args.calib_samples,
    )
    resnet_gradient = gradient_results_from_table(
        gradient_table,
        metric="accuracy",
        model_types=("resnet",),
        scopes=RESNET_SCOPES,
        calib_samples=args.calib_samples,
    )
    activation = activation_results_from_table(
        activation_table,
        metric="accuracy",
        calib_samples=args.calib_samples,
    )
    activation_perplexity = activation_results_from_table(
        activation_table,
        metric="perplexity",
        calib_samples=args.calib_samples,
    )
    rendered = render_tables(
        activation,
        gradient,
        vit_gradient,
        resnet_gradient,
        activation_perplexity,
        gradient_perplexity,
        latex=args.latex,
    ) + "\n"
    if args.output is None:
        sys.stdout.write(rendered)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)


if __name__ == "__main__":
    main()
