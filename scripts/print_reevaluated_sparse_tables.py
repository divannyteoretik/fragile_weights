"""Render the large-sample, iteration-50 MLP-DOWN and gradient scope tables."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from fragile_weights.common.table_output import dataframe_to_latex
from scripts.reevaluate_sparse_tables import (
    ACT_MODELS,
    DEFAULT_MLP_ASSET,
    DEFAULT_SCOPE_ASSET,
    GRAD_METHODS,
    SCOPES,
    TABLE_MODELS,
)
from scripts.table_output import render_markdown_table

DISPLAY_METHODS = ("abs_w", "abs_grad_x_w", "neg_grad_x_w")
HEADERS = {
    "baseline": "Initial",
    "swi": "SWI",
    "mwi": "MWI",
    "abs_w": r"$|w_i|$",
    "abs_grad_x_w": r"$|g_i \cdot w_i|$",
    "neg_grad_x_w": r"$-(g_i \cdot w_i)$",
    "mlp_down": "MLP-DOWN",
    "transformer_block_linear_no_bias": "Block linear",
    "transformer_block": "All block parameters",
    "all": "All parameters",
}


def build_table(frame: pd.DataFrame, *, table: str) -> pd.DataFrame:
    """Validate required cells and checkpoints, then pivot into display order."""
    if table not in ("mlp-down", "scopes"):
        raise ValueError(f"unknown table: {table}")
    required = {"model", "method", "scope", "iteration", "accuracy"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"reevaluation CSV is missing columns: {sorted(missing)}")
    if table == "mlp-down":
        selected = frame.loc[frame["scope"].eq("mlp_down")].copy()
        unknown = set(selected["model"]) - set(TABLE_MODELS)
        if unknown:
            raise ValueError(f"unexpected models in reevaluation CSV: {unknown}")
        models = [model for model in TABLE_MODELS if model in ACT_MODELS]
    else:
        selected = frame.loc[
            frame["model"].isin(TABLE_MODELS)
            & (
                frame["method"].eq("baseline")
                | (frame["method"].isin(GRAD_METHODS) & frame["scope"].isin(SCOPES))
            )
        ].copy()
        models = list(TABLE_MODELS)
    keys = ["model", "scope", "method"]
    duplicates = selected.duplicated(keys, keep=False)
    if duplicates.any():
        cells = selected.loc[duplicates, keys].drop_duplicates()
        raise ValueError(f"duplicate reevaluation cells:\n{cells.to_string(index=False)}")
    indexed = selected.set_index(keys)

    def accuracy(model: str, scope: str, method: str) -> float:
        key = (model, scope, method)
        if key not in indexed.index:
            raise ValueError(f"missing reevaluation cell for {model}/{scope}/{method}")
        result = indexed.loc[key]
        expected = 0 if method == "baseline" else 50
        if int(result["iteration"]) != expected:
            raise ValueError(f"{model}/{scope}/{method} must use iteration {expected}")
        return float(result["accuracy"])

    rows = []
    for model in models:
        row = {"Model": model, "baseline": accuracy(model, "mlp_down", "baseline")}
        if table == "mlp-down":
            methods = ("swi", "mwi", *DISPLAY_METHODS)
            unexpected = set(selected.loc[selected["model"].eq(model), "method"]) - {
                "baseline", *methods
            }
            if unexpected:
                raise ValueError(f"unexpected reevaluation cells for {model}: {unexpected}")
            row.update({method: accuracy(model, "mlp_down", method) for method in methods})
        else:
            row.update({
                scope: tuple(accuracy(model, scope, method) for method in DISPLAY_METHODS)
                for scope in SCOPES
            })
        rows.append(row)
    return pd.DataFrame.from_records(rows)


def format_accuracy(value: object) -> str:
    if isinstance(value, tuple):
        return " / ".join(format_accuracy(item) for item in value)
    return "--" if pd.isna(value) else f"{float(value):.3f}"


def render_table(frame: pd.DataFrame, *, table: str, latex: bool) -> str:
    headers = tuple(HEADERS.get(column, column) for column in frame.columns)
    alignments = ("l", *("r" for _ in frame.columns[1:]))
    if latex:
        caption = (
            "Mean accuracy evaluated on 1000 samples per task after 50 "
            "MLP-DOWN interventions. MWI removes one complete row per intervention; "
            "the other methods remove one scalar parameter."
            if table == "mlp-down" else
            "Mean accuracy evaluated on 1000 samples per task after 50 "
            "interventions. Each intervention cell reports $|w_i|$ / "
            "$|g_i \\cdot w_i|$ / $-(g_i \\cdot w_i)$ selection."
        )
        label = (
            "tab:sparse-mlp-down-large-eval-accuracy" if table == "mlp-down"
            else "tab:sparse-gradient-scope-large-eval-accuracy"
        )
        return dataframe_to_latex(
            frame,
            headers=headers,
            alignments=alignments,
            formatters={column: format_accuracy for column in frame.columns[1:]},
            raw_columns=set(frame.columns[1:]),
            escape_headers=False,
            caption=caption,
            label=label,
        )
    rows = [
        [str(values[0]), *(format_accuracy(value) for value in values[1:])]
        for values in frame.itertuples(index=False, name=None)
    ]
    title = "MLP-DOWN" if table == "mlp-down" else "Gradient scope"
    return f"### {title} accuracy at iteration 50\n\n" + render_markdown_table(
        headers, rows, alignments=("left", *("right" for _ in frame.columns[1:]))
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", choices=("all", "mlp-down", "scopes"), default="all")
    parser.add_argument("--mlp-csv", type=Path, default=DEFAULT_MLP_ASSET)
    parser.add_argument("--scope-csv", type=Path, default=DEFAULT_SCOPE_ASSET)
    parser.add_argument("--latex", action="store_true")
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs = []
    for table, path in (("mlp-down", args.mlp_csv), ("scopes", args.scope_csv)):
        if args.table not in ("all", table):
            continue
        frame = build_table(pd.read_csv(path, low_memory=False), table=table)
        outputs.append(render_table(frame, table=table, latex=args.latex))
    rendered = "\n\n".join(outputs) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
