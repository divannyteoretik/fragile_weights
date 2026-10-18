"""Helpers for rendering data frames as paper-ready LaTeX tables."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from typing import Any, Hashable

import pandas as pd

CellFormatter = str | Callable[[Any], Any]


def latex_escape(value: Any) -> str:
    """Escape a value for use as plain text in LaTeX."""
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    return "".join(replacements.get(character, character) for character in str(value))


def dataframe_to_latex(
    dataframe: pd.DataFrame,
    *,
    headers: Sequence[str] | None = None,
    alignments: Sequence[str] | None = None,
    formatters: Mapping[Any, CellFormatter] | None = None,
    raw_columns: Collection[Hashable] = (),
    escape_headers: bool = True,
    caption: str | None = None,
    label: str | None = None,
    environment: str = "table*",
    position: str = "t",
    size: str | None = "small",
) -> str:
    """Render a data frame using the project's ruled LaTeX table style.

    Captions, labels, and values in ``raw_columns`` are treated as LaTeX. Other
    cells are escaped. A formatter may be a callable or a standard format spec
    such as ``".2f"``.
    """
    columns = list(dataframe.columns)
    if headers is None:
        headers = [str(column) for column in columns]
    if len(headers) != len(columns):
        raise ValueError("headers must have the same length as dataframe columns")

    if alignments is None:
        alignments = [
            "r" if pd.api.types.is_numeric_dtype(dataframe[column]) else "l"
            for column in columns
        ]
    if len(alignments) != len(columns):
        raise ValueError("alignments must have the same length as dataframe columns")
    if any(alignment not in {"l", "c", "r"} for alignment in alignments):
        raise ValueError("alignments must be 'l', 'c', or 'r'")

    formatters = {} if formatters is None else formatters
    unknown_formatters = set(formatters).difference(columns)
    unknown_raw_columns = set(raw_columns).difference(columns)
    if unknown_formatters:
        raise ValueError(f"formatters contain unknown columns: {unknown_formatters}")
    if unknown_raw_columns:
        raise ValueError(f"raw_columns contain unknown columns: {unknown_raw_columns}")

    def render_cell(column: Hashable, value: Any) -> str:
        formatter = formatters.get(column)
        if callable(formatter):
            rendered = str(formatter(value))
        elif formatter is not None:
            rendered = format(value, formatter)
        else:
            rendered = str(value)
        return rendered if column in raw_columns else latex_escape(rendered)

    rendered_headers = (
        [latex_escape(header) for header in headers]
        if escape_headers
        else list(headers)
    )
    lines = [rf"\begin{{{environment}}}[{position}]", r"\centering"]
    if size:
        lines.append(rf"\{size}")
    if caption is not None:
        lines.append(rf"\caption{{{caption}}}")
    if label is not None:
        lines.append(rf"\label{{{label}}}")
    column_spec = "|" + "|".join(alignments) + "|"
    lines.extend(
        [
            rf"\begin{{tabular}}{{{column_spec}}}",
            r"\hline",
            " & ".join(rendered_headers) + r" \\",
            r"\hline",
        ]
    )
    for row in dataframe.itertuples(index=False, name=None):
        cells = [
            render_cell(column, value)
            for column, value in zip(columns, row, strict=True)
        ]
        lines.extend([" & ".join(cells) + " \\\\", r"\hline"])
    lines.extend([r"\end{tabular}", rf"\end{{{environment}}}"])
    return "\n".join(lines)
