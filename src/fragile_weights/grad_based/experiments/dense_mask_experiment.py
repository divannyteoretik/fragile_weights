"""Run dense-mask experiments across model-adapter configurations.

Each entry in the ``adapter_config`` grid is a complete configuration accepted
by one of the adapters in ``MODEL_ADAPTER_DICT``. This lets the same experiment
cover LLMs, MNIST MLPs, vision transformers, and ResNets.
"""

from __future__ import annotations

import argparse
import copy
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from fragile_weights import RESULTS_DIR, project_relative_path
from fragile_weights.common import util
from fragile_weights.common.util import log
from fragile_weights.grad_based import EXPERIMENT_FAMILY
from fragile_weights.grad_based.base.grad_helpers import MaskArtifact
from fragile_weights.grad_based.dataset_config import materialize_dataset_config
from fragile_weights.grad_based.experiments.experiments_common import (
    COMMON_ADAPTER_CONFIG,
    GRAD_SCORE_FNS,
    N_RANDOM_LAUNCHES,
    get_adapter_configs,
)
from fragile_weights.grad_based.image_classification.mnist_experiments import (
    train_from_grid,
)
from fragile_weights.grad_based.model_adapter_dict import MODEL_ADAPTER_DICT
from fragile_weights.grad_based.results import FragileWeightsLaunchResult
from fragile_weights.grad_based.run_simple_fragile_weights import (
    FragileWeightsConfig,
    make_default_res_fname,
    run_simple_fragile_weights,
)

LLM_MODELS = [
    "gpt2",
    #
    "meta-llama/llama-2-7b-hf",
    "meta-llama/llama-2-13b-hf",
    "meta-llama/Meta-Llama-3-8B",
    # "meta-llama/llama-3-70B",
    # "meta-llama/llama-3.1-405B",
    "mistralai/Mistral-7B-v0.1",
    "microsoft/phi-3-mini-4k-instruct",
    # "mistralai/Mixtral-8x7B-v0.1",
    "microsoft/phi-3-medium-4k-instruct",
    "google/gemma-2-2b",
    "google/gemma-2-9b",
    # "google/gemma-2-27b",
    #    "openai/gpt-oss-20b",
    #   "meta-models/Muse-Glimmer-30B",
]
LLM_MODELS = []
VIT_MODELS = ["facebook/deit-small-patch16-224"]
RESNET_MODELS = ["microsoft/resnet-34"]

DENSE_FRACTIONS = [0.001, 0.01]
DENSE_SCORE_FNS = [*GRAD_SCORE_FNS, "abs_w"]
DENSE_FILTERS = ["all", "all_no_norms_no_sinks"]
ABLATION_SCORE_FNS = {"abs_grad_x_w", "abs_w"}
MNIST_DENSE_FRACTIONS = [*DENSE_FRACTIONS, 0.05]
SCHEDULES = {"single": {"iterations": 1}}

# MNIST checkpoints are trained once before the experiment grid is expanded.
MNIST_TRAIN_GRID = {
    "optimizer": {
        "adam": torch.optim.Adam,
        "sgd": torch.optim.SGD,
    },
    # SGD only reaches about 0.34 at lr=0.0001 after 15 epochs.
    "lr": [0.01, 0.001],
    "seed": list(range(5)),
}
MNIST_CHECKPOINT_ACCURACIES = (0.70, 0.80)


def load_metrics_complete(
    path: Path, iterations: int
) -> FragileWeightsLaunchResult | None:
    """Load a complete metrics result without requiring its mask artifacts."""
    if not path.is_file():
        return None
    try:
        result = FragileWeightsLaunchResult.load(path)
    except (OSError, ValueError):
        return None
    if not result.history or result.history[-1].iteration != iterations:
        return None
    return result


def get_mnist_configs() -> dict[str, dict[str, Any]]:
    """Train/reuse MNIST runs and return configs for selected checkpoints."""
    log.info("training or loading MNIST checkpoints")
    checkpoint_grid = train_from_grid(
        MNIST_TRAIN_GRID,
        checkpoint_accuracies=MNIST_CHECKPOINT_ACCURACIES,
    )

    configs: dict[str, dict[str, Any]] = {}
    for checkpoint_name, (checkpoint_path, seed) in checkpoint_grid.items():
        if checkpoint_path.stem == "final":
            continue
        accuracy = float(checkpoint_path.stem.removeprefix("accuracy_"))
        if accuracy not in MNIST_CHECKPOINT_ACCURACIES:
            continue
        configs[f"mnist__{checkpoint_name}"] = materialize_dataset_config(
            {
                **COMMON_ADAPTER_CONFIG,
                "type": "mnistmlp",
                "model": project_relative_path(checkpoint_path),
                "dtype": "float32",
                "dataset": "ylecun/mnist",
                "dataset_name": None,
                "dataset_split": "train",
                "image_column": "image",
                "label_column": "label",
                "hidden_size": 256,
                "negative_slope": 0.0,
                "seed": seed,
            }
        )
    return configs


def get_experiment_adapter_configs(
    args: argparse.Namespace,
) -> dict[str, dict[str, Any]]:
    """Build this experiment's adapter grid, optionally including MNIST."""
    configs = get_adapter_configs(
        llm_models=LLM_MODELS,
        vit_models=VIT_MODELS,
        resnet_models=RESNET_MODELS,
    )
    if args.add_mnist:
        configs.update(get_mnist_configs())
    if not configs:
        raise ValueError("the adapter configuration grid is empty")
    return configs


def make_params_grid(
    adapter_configs: Mapping[str, dict[str, Any]],
) -> dict[str, Any]:
    return {
        "adapter_config": dict(adapter_configs),
        "grad_score_fn": DENSE_SCORE_FNS,
        "filter": DENSE_FILTERS,
        "schedule": SCHEDULES,
        "dense_fraction_per_iter": MNIST_DENSE_FRACTIONS,
    }


def dense_experiment(
    adapter_config: Mapping[str, Any],
    *,
    grad_score_fn: str,
    dense_fraction_per_iter: float,
    iterations: int,
    dense_relative_to_whole_model: bool = False,
    filenames_only: bool = False,
) -> Path:
    """Run a dense removal and compare its mask with control masks."""
    seed = int(adapter_config.get("seed", 0))
    torch.manual_seed(seed)
    experiment_config = FragileWeightsConfig(
        iterations=iterations,
        sparse_k_per_iter=0,
        dense_fraction_per_iter=dense_fraction_per_iter,
        dense_relative_to_whole_model=dense_relative_to_whole_model,
        score=grad_score_fn,
        seed=seed,
        save_mask_artifact=True,
    )

    additional_meta = dict(adapter_config)
    launch_config = {**additional_meta, **asdict(experiment_config)}
    out_dir = RESULTS_DIR / EXPERIMENT_FAMILY / "dense_masks"
    if adapter_config["type"] == "mnistmlp":
        out_dir /= "mnist"
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = out_dir / f"{make_default_res_fname(launch_config)}.zst"
    controls = [("inverse", True, None)] + [
        (variant, inverse, random_seed)
        for variant, inverse in (("random", False), ("random_inverse", True))
        for random_seed in range(N_RANDOM_LAUNCHES)
    ]
    result_basename = result_path.name.removesuffix(".json.zst")
    control_paths = []
    for variant, inverse, random_seed in controls:
        suffix = variant if random_seed is None else f"{variant}_{random_seed}"
        control_paths.append(
            (
                variant,
                inverse,
                random_seed,
                result_path.with_name(f"{result_basename}__{suffix}.json.zst"),
            )
        )

    if filenames_only:
        print(result_path)
        for _, _, _, path in control_paths:
            print(path)
        return result_path

    metrics_result = load_metrics_complete(result_path, iterations)
    if metrics_result is not None and all(
        load_metrics_complete(path, iterations) is not None
        for _, _, _, path in control_paths
    ):
        log.info(
            "reusing completed dense-mask experiment and controls: %s",
            result_path,
        )
        return result_path

    result = FragileWeightsLaunchResult.load_completed(result_path, iterations)
    if result is not None:
        log.info("reusing completed dense-mask experiment: %s", result_path)
    else:
        if result_path.exists():
            log.info("restarting incomplete dense-mask experiment: %s", result_path)
        adapter_type = adapter_config["type"]
        adapter = MODEL_ADAPTER_DICT[adapter_type].from_config(adapter_config)
        run_simple_fragile_weights(
            adapter,
            experiment_config,
            result_path=result_path,
            additional_meta=additional_meta,
        )
        del adapter
        util.free_accelerator_memory()

    result = FragileWeightsLaunchResult.load(result_path)
    mask_artifact_ref = result.history[-1].dense_removed_params
    if mask_artifact_ref is None:
        raise ValueError("no mask artifact found in the dense experiment result")
    if mask_artifact_ref.directory is None:
        raise ValueError("mask artifact has no directory; cannot reload masks")
    mask_artifact = MaskArtifact.load(mask_artifact_ref.directory)

    for variant, inverse, random_seed, path in control_paths:
        suffix = variant if random_seed is None else f"{variant}_{random_seed}"
        completed_control = load_metrics_complete(path, iterations)
        if completed_control is not None:
            log.info("skipping completed mask control: %s", path)
            continue
        if path.exists():
            log.info("restarting incomplete mask control: %s", path)

        log.info("=" * 100)
        log.info("applying %s mask", suffix)
        log.info("=" * 100)

        if random_seed is not None:
            torch.manual_seed(random_seed)

        adapter_type = adapter_config["type"]
        control_adapter = MODEL_ADAPTER_DICT[adapter_type].from_config(adapter_config)
        params_total = sum(
            parameter.numel() for parameter in control_adapter.target_model.parameters()
        )
        if random_seed is None:
            param_stats = mask_artifact.apply(
                control_adapter.target_model, inverse=inverse
            )
        else:
            param_stats = mask_artifact.randomized_apply(
                control_adapter.target_model, inverse=inverse, seed=random_seed
            )

        n_removed_total = sum(
            param_stat.n_removed for param_stat in param_stats.rm_info.values()
        )
        log.info("=" * 100)
        log.info(
            "removed %d elements, %.6f percent of total elements",
            n_removed_total,
            100 * n_removed_total / params_total,
        )

        control_result = copy.deepcopy(result)
        control_result.config["seed"] = seed if random_seed is None else random_seed
        control_result.config["mask_variant"] = variant
        last_iteration = control_result.history[-1]
        log.info("=" * 100)
        log.info("collecting topk act")
        last_iteration.act_collector = control_adapter.collect_topk_act()
        last_iteration.rm_param_stats = param_stats
        log.info("=" * 100)
        log.info("evaluating")
        last_iteration.eval_result = control_adapter.evaluate()
        util.write_json(control_result.model_dump(mode="json"), path)

        del last_iteration, control_result, control_adapter
        util.free_accelerator_memory()
        log.info("=" * 100)

    return result_path


def dense_experiment_from_grid(
    experiment_info: dict[str, Any], *, filenames_only: bool = False
) -> None:
    params = experiment_info["experiment_params"]
    adapter_config = {
        **params["adapter_config"],
        "filter": str(params["filter"]),
    }
    grad_score_fn = str(params["grad_score_fn"])
    if adapter_config["filter"] == "all_no_norms_no_sinks":
        if adapter_config["type"] == "mnistmlp":
            log.info("skipping no-norm ablation for MNIST MLP")
            return
        if grad_score_fn not in ABLATION_SCORE_FNS:
            log.info(
                "skipping score=%s for filter=all_no_norms_no_sinks",
                grad_score_fn,
            )
            return

    dense_fraction = float(params["dense_fraction_per_iter"])
    allowed_fractions = (
        MNIST_DENSE_FRACTIONS
        if adapter_config["type"] == "mnistmlp"
        else DENSE_FRACTIONS
    )
    if dense_fraction not in allowed_fractions:
        log.info(
            "skipping MNIST-only dense fraction %.4f for %s",
            dense_fraction,
            adapter_config["model"],
        )
        return

    schedule = params["schedule"]
    dense_experiment(
        adapter_config,
        grad_score_fn=grad_score_fn,
        dense_fraction_per_iter=dense_fraction,
        iterations=int(schedule["iterations"]),
        dense_relative_to_whole_model=True,
        filenames_only=filenames_only,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--add-mnist", action="store_true")
    parser.add_argument(
        "--filenames-only",
        action="store_true",
        help="print expected result filenames without running experiments",
    )
    parser.add_argument(
        "--device-map", choices=["cuda", "auto", "cpu", "mps"], default="auto"
    )
    parser.add_argument(
        "--dtype",
        choices=["float32", "float16", "bfloat16"],
        help="override the adapter default dtype",
    )
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument(
        "--streaming-cache-rounding",
        type=int,
        help="override the adapter default streaming-cache rounding",
    )
    args = parser.parse_args()

    COMMON_ADAPTER_CONFIG["device_map"] = args.device_map
    COMMON_ADAPTER_CONFIG["streaming"] = args.streaming
    if args.dtype is not None:
        COMMON_ADAPTER_CONFIG["dtype"] = args.dtype
    if args.streaming_cache_rounding is not None:
        COMMON_ADAPTER_CONFIG["streaming_cache_rounding"] = (
            args.streaming_cache_rounding
        )

    params_grid = make_params_grid(get_experiment_adapter_configs(args))

    def run_grid_point(experiment_info: dict[str, Any]) -> None:
        dense_experiment_from_grid(
            experiment_info,
            filenames_only=args.filenames_only,
        )

    util.grid_search_named(params_grid, run_grid_point)


if __name__ == "__main__":
    main()
