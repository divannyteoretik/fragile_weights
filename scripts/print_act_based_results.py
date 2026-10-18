#!/usr/bin/env python3
"""Print compact views of activation-based experiment result files.

Per-iteration evaluation details are replaced with average accuracy and
perplexity, and ``activation_info`` is replaced with its transformer-block
top-k and maximum absolute activation. Input tokens are omitted. Removed-weight
details can optionally be replaced with summary counts.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from fragile_weights.common import util

PACKED_ARRAY_KEYS = {"shape", "dtype", "data"}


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


def average_accuracy(eval_results: Mapping[str, Any]) -> float | None:
    """Average task accuracies from raw lm-eval or compact result mappings."""
    accuracy = eval_results.get("acc")
    if not isinstance(accuracy, Mapping):
        return numeric_mean([eval_results.get("accuracy")])
    task_results = accuracy.get("results", accuracy)
    if not isinstance(task_results, Mapping):
        return None

    values = []
    for result in task_results.values():
        if isinstance(result, Mapping):
            values.append(
                result.get("acc,none", result.get("acc", result.get("value")))
            )
        else:
            values.append(result)
    return numeric_mean(values)


def average_ppl(eval_results: Mapping[str, Any]) -> float | None:
    """Average per-dataset perplexity, also accepting a scalar perplexity."""
    perplexity = eval_results.get("ppl")
    if isinstance(perplexity, Mapping):
        return numeric_mean(perplexity.values())
    return numeric_mean([perplexity])


def evaluation_summary(eval_results: Any) -> dict[str, float | None] | None:
    if eval_results is None:
        return None
    if not isinstance(eval_results, Mapping):
        return {"avg_accuracy": None, "avg_ppl": None}
    return {
        "avg_accuracy": average_accuracy(eval_results),
        "avg_ppl": average_ppl(eval_results),
    }


def max_transformer_block_activation(activation_info: Any) -> float | None:
    """Return the largest saved transformer-block activation."""
    if not isinstance(activation_info, Mapping):
        return None
    topk = activation_info.get("transformer_block_topk")
    if not isinstance(topk, list) or not topk or not isinstance(topk[0], Mapping):
        return None
    maximum = topk[0].get("value")
    return abs(float(maximum)) if maximum is not None else None


def json_value(value: Any) -> Any:
    """Make retained msgpack values JSON-safe, unpacking serialized arrays."""
    if isinstance(value, dict):
        if PACKED_ARRAY_KEYS <= value.keys():
            return util.unpack_array(value).tolist()
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, bytes):
        return {"base64": base64.b64encode(value).decode("ascii")}
    return value


def summarize_weights_removed(weights_removed: Any) -> dict[str, Any] | None:
    """Count removed weights overall and by WeightInfo type and layer."""
    if weights_removed is None:
        return None
    if not isinstance(weights_removed, list):
        return {"count": None}

    by_type: dict[str, int] = {}
    by_layer: dict[str, int] = {}
    for weight in weights_removed:
        if not isinstance(weight, Mapping):
            continue
        weight_type = str(weight.get("type", "unknown"))
        layer_name = str(weight.get("layer_name", "unknown"))
        by_type[weight_type] = by_type.get(weight_type, 0) + 1
        by_layer[layer_name] = by_layer.get(layer_name, 0) + 1
    return {
        "count": len(weights_removed),
        "by_type": dict(sorted(by_type.items())),
        "by_layer": dict(sorted(by_layer.items())),
    }


def compact_result(
    experiment: Mapping[str, Any],
    path: Path,
    *,
    summarize_removed: bool = False,
) -> dict[str, Any]:
    """Build a JSON-safe view using the InferenceInfo field structure."""
    compact = {
        key: json_value(value)
        for key, value in experiment.items()
        if key != "inference_infos"
    }
    compact["path"] = str(path)

    inferences = experiment.get("inference_infos")
    compact_inferences: list[Any] = []
    if isinstance(inferences, list):
        for inference in inferences:
            if not isinstance(inference, Mapping):
                compact_inferences.append(json_value(inference))
                continue
            omitted = {"activation_info", "eval_results", "input_tokens"}
            if summarize_removed:
                omitted.add("weights_removed")
            compact_inference = {
                key: json_value(value)
                for key, value in inference.items()
                if key not in omitted
            }
            if summarize_removed:
                compact_inference["weights_removed_summary"] = (
                    summarize_weights_removed(inference.get("weights_removed"))
                )
            compact_inference["evaluation"] = evaluation_summary(
                inference.get("eval_results")
            )
            activation_info = inference.get("activation_info")
            compact_inference["max_transformer_block_act_value"] = (
                max_transformer_block_activation(activation_info)
            )
            compact_inference["transformer_block_topk_activations"] = (
                json_value(activation_info.get("transformer_block_topk"))
                if isinstance(activation_info, Mapping)
                else None
            )
            compact_inferences.append(compact_inference)
    elif inferences is not None:
        compact_inferences = [json_value(inferences)]
    compact["inference_infos"] = compact_inferences
    return compact


def expand_paths(paths: list[Path]) -> list[Path]:
    """Expand directory arguments to their immediate msgpack.lz4 children."""
    expanded: list[Path] = []
    for path in paths:
        if path.is_dir():
            expanded.extend(sorted(path.glob("*.msgpack.lz4")))
        elif path.is_file():
            expanded.append(path)
        else:
            raise FileNotFoundError(path)
    return expanded


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths", nargs="+", type=Path, help="result files or directories"
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        help="emit one compact JSON object per line instead of an indented array",
    )
    parser.add_argument(
        "--summarize-weights-removed",
        action="store_true",
        help="replace each weights_removed list with counts by type and layer",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = expand_paths(args.paths)
    if not paths:
        raise ValueError("no .msgpack.lz4 result files found")

    if args.compact:
        for path in paths:
            experiment = util.load_lz4_msgpack_obj(path)
            result = compact_result(
                experiment,
                path,
                summarize_removed=args.summarize_weights_removed,
            )
            print(json.dumps(result, separators=(",", ":")))
        return

    print("[")
    for index, path in enumerate(paths):
        if index:
            print(",")
        experiment = util.load_lz4_msgpack_obj(path)
        result = compact_result(
            experiment,
            path,
            summarize_removed=args.summarize_weights_removed,
        )
        rendered = json.dumps(result, indent=2)
        print("\n".join(f"  {line}" for line in rendered.splitlines()), end="")
    print("\n]")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1) from error
