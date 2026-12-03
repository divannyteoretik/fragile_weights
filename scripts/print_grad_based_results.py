#!/usr/bin/env python3
"""Print compact, useful views of sparse experiment result JSON files.

Evaluation details are replaced with averages, and the very large
``act_collector``, ``rm_param_stats``, ``dense_removed_params``, and
``selected_parameter_names`` fields are omitted. Every other field is retained.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from fragile_weights.common import util


def numeric_mean(values: Iterable[Any]) -> float | None:
    """Return the arithmetic mean of finite numeric values, or None."""
    numbers: list[float] = []
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            numbers.append(number)
    return sum(numbers) / len(numbers) if numbers else None


def average_llm_accuracy(eval_result: Mapping[str, Any]) -> float | None:
    """Average the ``value`` fields in an LLM's per-task accuracy results."""
    accuracy = eval_result.get("acc")
    if not isinstance(accuracy, Mapping):
        return None
    values = (
        result.get("value")
        for result in accuracy.values()
        if isinstance(result, Mapping)
    )
    return numeric_mean(values)


def average_llm_ppl(eval_result: Mapping[str, Any]) -> float | None:
    """Average per-dataset perplexity, also accepting a scalar perplexity."""
    perplexity = eval_result.get("ppl")
    if isinstance(perplexity, Mapping):
        return numeric_mean(perplexity.values())
    return numeric_mean([perplexity])


def evaluation_summary(
    eval_result: Any, *, model_type: str
) -> dict[str, float | None] | None:
    """Select the requested evaluation summary based on config mode/type."""
    if eval_result is None:
        return None
    if not isinstance(eval_result, Mapping):
        return {"accuracy": None}
    if model_type.lower() == "llm":
        return {
            "avg_accuracy": average_llm_accuracy(eval_result),
            "avg_ppl": average_llm_ppl(eval_result),
        }
    return {"accuracy": numeric_mean([eval_result.get("accuracy")])}


def max_global_activation(collector: Any) -> float | None:
    """Return the largest finite value across a collector's module top-k lists."""
    if not isinstance(collector, Mapping):
        return None
    modules = collector.get("topk_per_module")
    if not isinstance(modules, Mapping):
        return None

    values = (
        activation.get("value")
        for activations in modules.values()
        if isinstance(activations, list)
        for activation in activations
        if isinstance(activation, Mapping)
    )
    finite_values: list[float] = []
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            finite_values.append(number)
    return max(finite_values, default=None)


def aggregate_sparse_removals(removals: Any) -> dict[str, int]:
    """Count sparse removals by parameter name."""
    aggregated: dict[str, int] = {}
    if not isinstance(removals, list):
        return aggregated
    for removal in removals:
        if not isinstance(removal, Mapping):
            continue
        parameter_info = removal.get("parameter_info")
        if not isinstance(parameter_info, Mapping):
            continue
        layer_name = parameter_info.get("parameter_name")
        if isinstance(layer_name, str):
            aggregated[layer_name] = aggregated.get(layer_name, 0) + 1
    return aggregated


def compact_result(
    result: Mapping[str, Any], path: Path, *, aggregate_removals: bool = False
) -> dict[str, Any]:
    """Build a result view without large collector/removal-stat objects."""
    config = result.get("config")
    config_mapping = config if isinstance(config, Mapping) else {}
    model_type = str(config_mapping.get("mode") or config_mapping.get("type") or "")

    compact = {
        key: value
        for key, value in result.items()
        if key not in {"history", "selected_parameter_names"}
    }
    compact["path"] = str(path)
    compact_history: list[Any] = []
    history = result.get("history")
    if isinstance(history, list):
        for step in history:
            if not isinstance(step, Mapping):
                compact_history.append(step)
                continue
            compact_step = {
                key: value
                for key, value in step.items()
                if key
                not in {
                    "act_collector",
                    "rm_param_stats",
                    "dense_removed_params",
                    "eval_result",
                }
            }
            if aggregate_removals:
                compact_step["sparse_removed_params"] = aggregate_sparse_removals(
                    step.get("sparse_removed_params")
                )
            compact_step["evaluation"] = evaluation_summary(
                step.get("eval_result"), model_type=model_type
            )
            compact_step["max_global_act_value"] = max_global_activation(
                step.get("act_collector")
            )
            compact_history.append(compact_step)
    elif history is not None:
        compact_history = [history]
    compact["history"] = compact_history
    return compact


def expand_paths(paths: list[Path]) -> list[Path]:
    """Expand directory arguments to their immediate JSON children."""
    expanded: list[Path] = []
    for path in paths:
        if path.is_dir():
            expanded.extend(sorted((*path.glob("*.json"), *path.glob("*.json.zst"))))
        elif path.is_file():
            expanded.append(path)
        else:
            raise FileNotFoundError(path)
    return expanded


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths",
        nargs="+",
        type=Path,
        help="result JSON files or directories",
    )
    parser.add_argument(
        "--aggregate-removals",
        action="store_true",
        help="replace sparse_removed_params with removal counts by layer",
    )
    return parser.parse_args()


def load_result(path: Path) -> Mapping[str, Any]:
    result = util.load_json(path)
    if not isinstance(result, Mapping):
        raise ValueError(f"top-level JSON value is not an object: {path}")
    return result


def main() -> None:
    args = parse_args()
    paths = expand_paths(args.paths)
    if not paths:
        raise ValueError("no JSON result files found")

    print("[")
    for index, path in enumerate(paths):
        if index:
            print(",")
        rendered = json.dumps(
            compact_result(
                load_result(path), path, aggregate_removals=args.aggregate_removals
            ),
            indent=2,
        )
        # Indent each object so the streamed output is also one valid JSON array.
        print("\n".join(f"  {line}" for line in rendered.splitlines()), end="")
    print("\n]")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1) from error
