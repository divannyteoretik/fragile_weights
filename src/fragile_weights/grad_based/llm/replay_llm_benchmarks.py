#!/usr/bin/env python3
"""Replay recorded LLM removals with a different set of accuracy benchmarks.

The source must be a replayable gradient-based LLM ``.json`` or ``.json.zst``
result. Recorded removals are applied exactly; gradients are not recomputed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from transformers import set_seed

from fragile_weights import project_relative_path
from fragile_weights.common import util
from fragile_weights.grad_based.llm.llm_adapter import LLMModelAdapter
from fragile_weights.grad_based.replay_fragile_weights import (
    default_replay_output_path,
    replay_result,
)
from fragile_weights.grad_based.results import FragileWeightsLaunchResult


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch-result-file", type=Path, required=True)
    parser.add_argument(
        "--accuracy-tasks",
        nargs="+",
        required=True,
        metavar="TASK",
        help="lm-eval task names that replace the tasks saved in the result",
    )
    parser.add_argument(
        "--accuracy-samples",
        type=int,
        help=(
            "evaluation sample limit; defaults to the saved eval_samples value "
            "and also applies to perplexity tasks"
        ),
    )
    parser.add_argument("--out-file", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device-map", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"])
    args = parser.parse_args()
    if args.accuracy_samples is not None and args.accuracy_samples < 1:
        parser.error("--accuracy-samples must be positive")
    return args


def main() -> None:
    args = parse_args()
    source_path = args.launch_result_file
    output_path = args.out_file or default_replay_output_path(source_path, "replay")
    if output_path.resolve() == source_path.resolve():
        raise ValueError("output must not overwrite the source result")
    if output_path.exists():
        raise FileExistsError(f"output already exists: {output_path}")

    source = FragileWeightsLaunchResult.load(source_path)
    source.validate_for_replay()
    load_config = dict(source.config)
    adapter_type = load_config.get("mode", load_config.get("type", "llm"))
    if adapter_type != "llm":
        raise ValueError(
            f"expected an LLM launch result, found adapter type {adapter_type!r}"
        )

    load_config["accuracy_tasks"] = args.accuracy_tasks
    if args.accuracy_samples is not None:
        load_config["eval_samples"] = args.accuracy_samples
    if int(load_config.get("eval_samples", 0)) < 1:
        raise ValueError(
            "the source disables evaluation; pass a positive --accuracy-samples"
        )
    for key in ("device_map", "dtype"):
        value = getattr(args, key)
        if value is not None:
            load_config[key] = value

    seed = args.seed if args.seed is not None else int(load_config.get("seed", 0))
    set_seed(seed)
    adapter = LLMModelAdapter.from_config(load_config)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result = replay_result(
        adapter,
        source.model_copy(update={"config": load_config}),
        result_path=output_path,
        seed=seed,
    )
    result.config["replay"]["source_result"] = project_relative_path(source_path)
    util.write_json(result.model_dump(mode="json"), output_path)
    util.log.info("saved LLM benchmark replay result: %s", output_path)


if __name__ == "__main__":
    main()
