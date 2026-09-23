import argparse
import subprocess
from dataclasses import asdict
from typing import Any

from fragile_weights import RESULTS_DIR
from fragile_weights.common import util
from fragile_weights.config.dataset_configs import LLM_EVAL_ACC_TASKS
from fragile_weights.grad_based import EXPERIMENT_FAMILY
from fragile_weights.grad_based.experiments.experiments_common import (
    COMMON_ADAPTER_CONFIG,
    GRAD_SCORE_FNS,
    LLM_ADAPTER_CONFIG,
)
from fragile_weights.grad_based.model_adapter_dict import MODEL_ADAPTER_DICT
from fragile_weights.grad_based.results import FragileWeightsLaunchResult
from fragile_weights.grad_based.run_simple_fragile_weights import (
    FragileWeightsConfig,
    make_default_res_fname,
    run_simple_fragile_weights,
)

# we do this experiment mainly for accuracy evals
LLM_ADAPTER_CONFIG["accuracy_tasks"] = tuple(LLM_EVAL_ACC_TASKS)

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

MODELS_ARR = MASSIVE_WEIGHTS_MODELS_BROKEN + MASSIVE_WEIGHTS_MODELS_INTERESTING
MODELS_ARR += [
    # "gpt2",  # mostly for ppl
    "openai/gpt-oss-20b",
    # "meta-models/Muse-Glimmer-30B",
    # "Qwen/Qwen3.8-27B",
]

FILTER_ARR = ["all"]

N_ITERATIONS = 50

N_RANDOM_LAUNCHES = 3

SPARSE_GRID = {
    "model": MODELS_ARR,
    "score": GRAD_SCORE_FNS,
    "filter": FILTER_ARR,
}

RANDOMIZE_X_FACTOR_ARR = [1, 2]


def sparse_experiment(experiment_info: dict[str, Any]) -> None:
    params = experiment_info["experiment_params"]
    model_path = params["model"]
    score = params["score"]
    filter = params["filter"]
    config = {
        **COMMON_ADAPTER_CONFIG,
        **LLM_ADAPTER_CONFIG,
        "model": model_path,
        "type": "llm",
        "filter": filter,
    }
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
    result_path = res_dir / make_default_res_fname(launch_config)

    completed = FragileWeightsLaunchResult.load_completed(
        result_path, experiment_config.iterations
    )
    if completed is not None:
        util.log.info("reusing completed sparse experiment: %s", result_path)
    else:
        adapter = MODEL_ADAPTER_DICT["llm"].from_config(config)
        run_simple_fragile_weights(
            adapter,
            experiment_config,
            additional_meta=additional_meta,
            result_path=result_path,
        )
        del adapter

    for randomize_x_factor in RANDOMIZE_X_FACTOR_ARR:
        for seed in range(N_RANDOM_LAUNCHES):
            control_path = result_path.with_name(
                f"{result_path.stem}__random_x{randomize_x_factor}__seed_{seed}.json"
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--device-map", choices=["cuda", "auto", "cpu", "mps"], default="auto"
    )
    parser.add_argument(
        "--dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16"
    )

    args = parser.parse_args()
    COMMON_ADAPTER_CONFIG["device_map"] = args.device_map
    COMMON_ADAPTER_CONFIG["dtype"] = args.dtype

    util.grid_search_named(SPARSE_GRID, sparse_experiment)
