"""Run sparse fragile-weight experiments for language and vision models."""

from __future__ import annotations

import argparse
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from typing import Any

from fragile_weights import RESULTS_DIR
from fragile_weights.common import util
from fragile_weights.config.dataset_configs import LLM_EVAL_ACC_TASKS
from fragile_weights.grad_based import EXPERIMENT_FAMILY
from fragile_weights.grad_based.experiments.experiments_common import (
    COMMON_ADAPTER_CONFIG,
    GRAD_SCORE_FNS,
    get_adapter_configs,
)
from fragile_weights.grad_based.model_adapter_dict import MODEL_ADAPTER_DICT
from fragile_weights.grad_based.results import FragileWeightsLaunchResult
from fragile_weights.grad_based.run_simple_fragile_weights import (
    FragileWeightsConfig,
    make_default_res_fname,
    run_simple_fragile_weights,
)

MASSIVE_WEIGHTS_MODELS_BROKEN = [
    "meta-llama/llama-2-7b-hf",
    "meta-llama/llama-2-13b-hf",
    "meta-llama/Meta-Llama-3-8B",
    # "meta-llama/llama-3-70B",
    # "meta-llama/llama-3.1-405B",
    "mistralai/Mistral-7B-v0.1",
    "microsoft/phi-3-mini-4k-instruct",
]

MASSIVE_WEIGHTS_MODELS_INTERESTING = [
    # "mistralai/Mixtral-8x7B-v0.1",
    "microsoft/phi-3-medium-4k-instruct",
    "google/gemma-2-2b",
    "google/gemma-2-9b",
    # "google/gemma-2-27b",
]

LLM_MODELS = MASSIVE_WEIGHTS_MODELS_BROKEN + MASSIVE_WEIGHTS_MODELS_INTERESTING
LLM_MODELS += [
    "gpt2",  # mostly for perplexity
    "openai/gpt-oss-20b",
    "meta-models/Muse-Glimmer-30B",
    # "Qwen/Qwen3.8-27B",
]
VIT_MODELS = ["facebook/deit-small-patch16-224"]
RESNET_MODELS = ["microsoft/resnet-34"]

FILTERS = ["all"]
SPARSE_SCORE_FNS = [*GRAD_SCORE_FNS, "abs_w"]
ADDITIONAL_LAUNCH_GRIDS = [
    (
        {"llm", "vit"},
        SPARSE_SCORE_FNS,
        ["transformer_block"],
    ),
    (
        {"llm", "vit"},
        SPARSE_SCORE_FNS,
        ["mlp_down", "transformer_block_linear_no_bias"],
    ),
    (
        {"resnet"},
        SPARSE_SCORE_FNS,
        ["resnet_block_conv_no_bias", "linear_conv_no_bias"],
    ),
]
N_ITERATIONS = 50
N_RANDOM_LAUNCHES = 3
IMAGE_EVAL_SAMPLES = 2000
RANDOMIZE_X_FACTORS = [1, 2]
RANDOMIZED_FILTERS = {"all"}
RANDOMIZED_SCORES = set(GRAD_SCORE_FNS)


def make_params_grid(
    adapter_configs: Mapping[str, dict[str, Any]],
    *,
    scores: Sequence[str] = SPARSE_SCORE_FNS,
    filters: Sequence[str] = FILTERS,
) -> dict[str, Any]:
    """Build the named parameter grid consumed by ``grid_search_named``."""
    if not adapter_configs:
        raise ValueError("the adapter configuration grid is empty")
    return {
        "adapter_config": dict(adapter_configs),
        "score": list(scores),
        "filter": list(filters),
    }


def sparse_experiment(experiment_info: dict[str, Any]) -> None:
    """Run one sparse experiment and its randomized replay controls."""
    params = experiment_info["experiment_params"]
    score = str(params["score"])
    param_filter = str(params["filter"])
    config = {
        **dict(params["adapter_config"]),
        "filter": param_filter,
    }
    adapter_type = str(config["type"])

    experiment_config = FragileWeightsConfig(
        iterations=N_ITERATIONS,
        sparse_k_per_iter=1,
        score=score,
        seed=0,
    )
    additional_meta = dict(config)
    launch_config = {**additional_meta, **asdict(experiment_config)}

    res_dir = RESULTS_DIR / EXPERIMENT_FAMILY / "sparse_experiments"
    res_dir.mkdir(parents=True, exist_ok=True)
    result_path = res_dir / f"{make_default_res_fname(launch_config)}.zst"

    completed = FragileWeightsLaunchResult.load_completed(
        result_path, experiment_config.iterations
    )
    if completed is not None:
        util.log.info("reusing completed sparse experiment: %s", result_path)
    else:
        adapter = MODEL_ADAPTER_DICT[adapter_type].from_config(config)
        run_simple_fragile_weights(
            adapter,
            experiment_config,
            additional_meta=additional_meta,
            result_path=result_path,
        )
        del adapter

    if score not in RANDOMIZED_SCORES or param_filter not in RANDOMIZED_FILTERS:
        util.log.info(
            "skipping random controls for score=%s filter=%s", score, param_filter
        )
        return

    random_dir = res_dir / "random"
    random_dir.mkdir(parents=True, exist_ok=True)
    for randomize_x_factor in RANDOMIZE_X_FACTORS:
        for seed in range(N_RANDOM_LAUNCHES):
            result_basename = result_path.name.removesuffix(".json.zst")
            control_path = random_dir / (
                f"{result_basename}__random_x{randomize_x_factor}__seed_{seed}.json.zst"
            )
            completed = FragileWeightsLaunchResult.load_completed(
                control_path, experiment_config.iterations
            )
            if completed is not None:
                util.log.info("reusing completed randomized replay: %s", control_path)
                continue
            if control_path.exists():
                util.log.info(
                    "restarting incomplete randomized replay: %s", control_path
                )
                control_path.unlink()
            subprocess.run(
                [
                    "uv",
                    "run",
                    "-m",
                    "fragile_weights.grad_based.replay_fragile_weights",
                    "--launch-result-file",
                    str(result_path),
                    "--out-file",
                    str(control_path),
                    "--randomize",
                    "--randomize-x-factor",
                    str(randomize_x_factor),
                    "--seed",
                    str(seed),
                ],
                check=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device-map", choices=["cuda", "auto", "cpu", "mps"], default="auto"
    )
    parser.add_argument(
        "--dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16"
    )
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument("--streaming-cache-rounding", type=int, default=2000)
    args = parser.parse_args()

    COMMON_ADAPTER_CONFIG["device_map"] = args.device_map
    COMMON_ADAPTER_CONFIG["dtype"] = args.dtype
    COMMON_ADAPTER_CONFIG["streaming"] = args.streaming

    adapter_configs = get_adapter_configs(
        llm_models=LLM_MODELS,
        vit_models=VIT_MODELS,
        resnet_models=RESNET_MODELS,
        # we compute accuracy in this experiment
        llm_overrides={"accuracy_tasks": tuple(LLM_EVAL_ACC_TASKS)},
        image_overrides={
            "dtype": "float32",
            # "device": "cpu", # to launch on a macbook
            "eval_samples": IMAGE_EVAL_SAMPLES,
            "streaming_cache_rounding": args.streaming_cache_rounding,
        },
    )
    params_grid = make_params_grid(adapter_configs)
    util.grid_search_named(params_grid, sparse_experiment)

    for adapter_types, scores, filters in ADDITIONAL_LAUNCH_GRIDS:
        matching_configs = {
            name: config
            for name, config in adapter_configs.items()
            if config["type"] in adapter_types
        }
        if matching_configs:
            additional_grid = make_params_grid(
                matching_configs,
                scores=scores,
                filters=filters,
            )
            util.grid_search_named(additional_grid, sparse_experiment)


if __name__ == "__main__":
    main()
