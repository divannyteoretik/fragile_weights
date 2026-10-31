"""Small dependency-free helpers for aligned Markdown tables."""

from __future__ import annotations

from collections.abc import Sequence


def render_markdown_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    *,
    alignments: Sequence[str] | None = None,
) -> str:
    """Render a padded Markdown table with per-column alignment."""
    if not headers:
        raise ValueError("a table must have at least one column")
    if any(len(row) != len(headers) for row in rows):
        raise ValueError("every row must have the same number of cells as headers")

    if alignments is None:
        alignments = ("left",) * len(headers)
    if len(alignments) != len(headers):
        raise ValueError("alignments must have the same length as headers")
    if any(alignment not in {"left", "right", "center"} for alignment in alignments):
        raise ValueError("alignments must be 'left', 'right', or 'center'")

    widths = [
        max(
            5 if alignments[index] == "center" else 4,
            len(header),
            *(len(row[index]) for row in rows),
        )
        for index, header in enumerate(headers)
    ]

    def aligned(cells: Sequence[str]) -> str:
        rendered: list[str] = []
        for cell, width, alignment in zip(cells, widths, alignments, strict=True):
            if alignment == "right":
                rendered.append(cell.rjust(width))
            elif alignment == "center":
                rendered.append(cell.center(width))
            else:
                rendered.append(cell.ljust(width))
        return "| " + " | ".join(rendered) + " |"

    separators: list[str] = []
    for width, alignment in zip(widths, alignments, strict=True):
        if alignment == "right":
            separators.append("-" * (width - 1) + ":")
        elif alignment == "center":
            separators.append(":" + "-" * (width - 2) + ":")
        else:
            separators.append(":" + "-" * (width - 1))

    return "\n".join(
        [aligned(headers), "| " + " | ".join(separators) + " |", *map(aligned, rows)]
    )
