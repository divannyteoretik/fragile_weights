#!/usr/bin/env python3
"""Print removals needed to reach an accuracy threshold."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import pandas as pd

from fragile_weights.grad_based.base.grad_score_fn import GRAD_SCORE_FN
from scripts.print_sparse_accuracy_tables import model_display_name
from scripts.result_tables import (
    build_activation_result_table,
    build_gradient_result_table,
    load_or_build_activation_result_table,
    load_or_build_gradient_result_table,
)
from scripts.table_output import render_markdown_table

ACT_METHODS = ("swi", "mwi")
GRAD_METHODS = tuple(sorted(GRAD_SCORE_FN))
DEFAULT_ACT_CACHE = Path("assets/derived/act_based/exp_03_breaking_models.csv.gz")
DEFAULT_GRAD_CACHE = Path("assets/derived/grad_based/sparse_experiments.csv.gz")
SCOPES = (
    "mlp_down",
    "transformer_block_linear_no_bias",
    "transformer_block",
    "resnet_block_conv_no_bias",
    "linear_conv_no_bias",
    "all",
)


def _selected_launches(
    frame: pd.DataFrame,
    *,
    method: str,
    calib_samples: int,
    scope: str,
    model_type: str,
) -> pd.DataFrame:
    if method in ACT_METHODS:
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
        required = {method_column, calib_column}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(
                f"activation result table is missing columns: {sorted(missing)}"
            )
        selected = frame.loc[
            frame[method_column].eq(method)
            & pd.to_numeric(frame[calib_column], errors="coerce").eq(calib_samples)
        ]
        if "randomized" in selected.columns:
            selected = selected.loc[selected["randomized"].eq(False)]
        return selected

    required = {
        "config.score",
        "config.filter",
        "config.datasets.calibration.n_samples",
        "model_type",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(
            f"gradient result table is missing columns: {sorted(missing)}"
        )
    selected = frame.loc[
        frame["config.score"].eq(method)
        & frame["config.filter"].eq(scope)
        & frame["model_type"].eq(model_type)
        & pd.to_numeric(
            frame["config.datasets.calibration.n_samples"], errors="coerce"
        ).eq(calib_samples)
    ]
    if "replay_randomize" in selected.columns:
        selected = selected.loc[selected["replay_randomize"].eq(False)]
    return selected


def build_threshold_table(
    frame: pd.DataFrame,
    *,
    accuracy_threshold: float,
    method: str = "swi",
    calib_samples: int = 8,
    scope: str = "mlp_down",
    model_type: str = "llm",
) -> pd.DataFrame:
    """Return one row per model for an activation- or gradient-based method."""
    if method not in (*ACT_METHODS, *GRAD_METHODS):
        raise ValueError(f"unknown removal method: {method!r}")
    required = {
        "source_path",
        "model",
        "iteration",
        "removed_weights",
        "accuracy",
        "max_activation",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"result table is missing columns: {sorted(missing)}")

    selected = _selected_launches(
        frame,
        method=method,
        calib_samples=calib_samples,
        scope=scope,
        model_type=model_type,
    ).copy()
    if selected.empty:
        condition = (
            f"method={method!r}, calibration samples={calib_samples}"
            if method in ACT_METHODS
            else f"method={method!r}, scope={scope!r}, model type={model_type!r}, "
            f"calibration samples={calib_samples}"
        )
        raise ValueError(f"no non-randomized launches match {condition}")

    candidates: list[dict[str, object]] = []
    for source_path, launch in selected.groupby("source_path", sort=False):
        model = model_display_name(str(launch.iloc[0]["model"]))
        iterations = pd.to_numeric(launch["iteration"], errors="coerce")
        baseline = launch.loc[iterations.eq(0)]
        if len(baseline) != 1:
            raise ValueError(
                f"{source_path} must contain exactly one iteration-zero row; "
                f"found {len(baseline)}"
            )
        try:
            initial_maxabs_value = float(baseline.iloc[0]["max_activation"])
        except (TypeError, ValueError):
            initial_maxabs_value = math.nan
        initial_maxabs = (
            initial_maxabs_value if math.isfinite(initial_maxabs_value) else None
        )
        n_params = None
        if "n_params" in baseline.columns:
            try:
                n_params_value = float(baseline.iloc[0]["n_params"])
            except (TypeError, ValueError):
                n_params_value = math.nan
            if math.isfinite(n_params_value):
                n_params = int(n_params_value)

        accuracies = pd.to_numeric(launch["accuracy"], errors="coerce")
        removals = pd.to_numeric(launch["removed_weights"], errors="coerce")
        reached = launch.loc[accuracies.le(accuracy_threshold) & removals.notna()]
        n_removed_total = (
            None
            if reached.empty
            else int(
                pd.to_numeric(reached["removed_weights"], errors="raise").min()
            )
        )
        if "removed_weights_step" in launch.columns:
            step_removals = pd.to_numeric(
                launch.loc[iterations.gt(0), "removed_weights_step"],
                errors="coerce",
            ).dropna()
        else:
            ordered_removals = pd.to_numeric(
                launch.assign(_iteration=iterations)
                .sort_values("_iteration", kind="stable")["removed_weights"],
                errors="coerce",
            )
            step_removals = ordered_removals.diff().dropna()
        per_iteration = sorted({int(value) for value in step_removals if value > 0})
        n_rm_per_iter = per_iteration[0] if len(per_iteration) == 1 else None
        candidates.append(
            {
                "model": model,
                "n_params": n_params,
                "initial_maxabs": initial_maxabs,
                "n_rm_per_iter": n_rm_per_iter,
                "n_removed_total": n_removed_total,
                "source_path": str(source_path),
            }
        )

    # A model can have repeated launches (for example, results collected in
    # separate batches). Report the launch that reaches the threshold with the
    # fewest removals. If none reaches it, retain one deterministic launch.
    rows: list[dict[str, object]] = []
    candidates_by_model: dict[str, list[dict[str, object]]] = {}
    for candidate in candidates:
        candidates_by_model.setdefault(str(candidate["model"]), []).append(candidate)
    for model_candidates in candidates_by_model.values():
        best = min(
            model_candidates,
            key=lambda row: (
                row["n_removed_total"] is None,
                math.inf
                if row["n_removed_total"] is None
                else int(row["n_removed_total"]),
                str(row["source_path"]),
            ),
        )
        rows.append(
            {
                "model": best["model"],
                "n_params": best["n_params"],
                "initial_maxabs": best["initial_maxabs"],
                "n_rm_per_iter": best["n_rm_per_iter"],
                "n_removed_total": best["n_removed_total"],
            }
        )

    return pd.DataFrame(rows).sort_values(
        "model", key=lambda values: values.str.lower(), ignore_index=True
    )


def minimum_method_table(
    frame: pd.DataFrame, methods: list[str]
) -> pd.DataFrame:
    """Keep the method requiring the fewest removals for each model."""
    method_order = {method: index for index, method in enumerate(methods)}
    rows: list[dict[str, object]] = []
    for _, candidates in frame.groupby("model", sort=False):
        best = min(
            candidates.to_dict(orient="records"),
            key=lambda row: (
                pd.isna(row["n_removed_total"]),
                math.inf
                if pd.isna(row["n_removed_total"])
                else int(row["n_removed_total"]),
                method_order[str(row["method"])],
            ),
        )
        rows.append(best)
    return pd.DataFrame(rows).sort_values(
        "model", key=lambda values: values.str.lower(), ignore_index=True
    )


def order_table(frame: pd.DataFrame, order_by: str) -> pd.DataFrame:
    """Sort rows by a display column, using model name as a stable tie-breaker."""
    if order_by not in {
        "model",
        "n_params",
        "initial_maxabs",
        "n_rm_per_iter",
        "n_removed_total",
    }:
        raise ValueError(f"unknown table ordering: {order_by!r}")
    ordered = frame.assign(_model_sort=frame["model"].str.lower())
    if order_by == "model":
        sort_columns = ["_model_sort"]
    else:
        sort_columns = [order_by, "_model_sort"]
    return (
        ordered.sort_values(sort_columns, kind="stable", na_position="last")
        .drop(columns="_model_sort")
        .reset_index(drop=True)
    )


def render_table(frame: pd.DataFrame) -> str:
    show_method = "method" in frame.columns
    rows = []
    for row in frame.itertuples(index=False):
        values = [
            str(row.model),
            "--"
            if pd.isna(getattr(row, "n_params", None))
            else f"{int(row.n_params):,}",
        ]
        if show_method:
            values.append(str(row.method))
        values.extend(
            (
                "--"
                if pd.isna(row.initial_maxabs)
                else f"{float(row.initial_maxabs):g}",
                "--"
                if pd.isna(row.n_removed_total)
                else str(int(row.n_removed_total)),
                "--"
                if pd.isna(row.n_rm_per_iter)
                else str(int(row.n_rm_per_iter)),
            )
        )
        rows.append(tuple(values))
    headers = (
        (
            "model",
            "n params",
            "method",
            "initial maxabs",
            "n_removed_total",
            "n_rm_per_iter",
        )
        if show_method
        else (
            "model",
            "n params",
            "initial maxabs",
            "n_removed_total",
            "n_rm_per_iter",
        )
    )
    alignments = (
        ("left", "right", "left", "right", "right", "right")
        if show_method
        else ("left", "right", "right", "right", "right")
    )
    return render_markdown_table(headers, rows, alignments=alignments)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "accuracy_threshold",
        type=float,
        help="target mean accuracy; a row at or below it counts as reached",
    )
    parser.add_argument(
        "result_files",
        type=Path,
        nargs="*",
        help="raw result files; omit to use every row in the default cache",
    )
    parser.add_argument(
        "--method",
        choices=(*ACT_METHODS, *GRAD_METHODS),
        action="append",
        help=(
            "activation or gradient score method; repeat for multiple methods "
            "(default: swi)"
        ),
    )
    parser.add_argument(
        "--scope",
        choices=SCOPES,
        default="mlp_down",
        help="parameter scope for gradient methods (default: mlp_down)",
    )
    parser.add_argument(
        "--model-type",
        choices=("llm", "vit", "resnet"),
        default="llm",
        help="model type for gradient methods (default: llm)",
    )
    parser.add_argument("--calib-samples", type=int, default=8)
    parser.add_argument(
        "--order-by",
        choices=(
            "model",
            "n_params",
            "initial_maxabs",
            "n_rm_per_iter",
            "n_removed_total",
        ),
        default="n_params",
        help="table sort column (default: n_params)",
    )
    cache_group = parser.add_mutually_exclusive_group()
    cache_group.add_argument(
        "--cache",
        type=Path,
        help="iteration-level cache (default chosen from --method)",
    )
    cache_group.add_argument(
        "--no-cache",
        action="store_true",
        help="parse the supplied raw result files without using a cache",
    )
    parser.add_argument(
        "--rebuild-cache",
        action="store_true",
        help="rebuild the selected cache from the supplied raw result files",
    )
    parser.add_argument("--workers", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.method is None:
        args.method = ["swi"]
    if not math.isfinite(args.accuracy_threshold):
        parser.error("accuracy_threshold must be finite")
    if args.no_cache and not args.result_files:
        parser.error("--no-cache requires at least one result file")
    if args.rebuild_cache and args.no_cache:
        parser.error("--rebuild-cache cannot be used with --no-cache")
    return args


def main() -> None:
    args = parse_args()
    gradient_methods = [method in GRAD_METHODS for method in args.method]
    if any(gradient_methods) and not all(gradient_methods):
        raise ValueError(
            "activation and gradient methods cannot be combined in one invocation"
        )
    gradient_method = all(gradient_methods)
    cache = args.cache or (
        DEFAULT_GRAD_CACHE if gradient_method else DEFAULT_ACT_CACHE
    )
    if args.no_cache:
        frame = (
            build_gradient_result_table(args.result_files, workers=args.workers)
            if gradient_method
            else build_activation_result_table(args.result_files, workers=args.workers)
        )
    else:
        frame = (
            load_or_build_gradient_result_table(
                args.result_files,
                cache,
                rebuild=args.rebuild_cache,
                workers=args.workers,
            )
            if gradient_method
            else load_or_build_activation_result_table(
                args.result_files,
                cache,
                rebuild=args.rebuild_cache,
                workers=args.workers,
            )
        )
    tables = []
    for method in args.method:
        method_table = build_threshold_table(
            frame,
            accuracy_threshold=args.accuracy_threshold,
            method=method,
            calib_samples=args.calib_samples,
            scope=args.scope,
            model_type=args.model_type,
        )
        if len(args.method) > 1:
            method_table.insert(1, "method", method)
        tables.append(method_table)
    table = pd.concat(tables, ignore_index=True)
    if len(args.method) > 1:
        table = minimum_method_table(table, args.method)
    table = order_table(table, args.order_by)
    rendered = render_table(table) + "\n"
    if args.output is None:
        sys.stdout.write(rendered)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)


if __name__ == "__main__":
    main()
