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

from fragile_weights import RESULTS_DIR
from fragile_weights.common import util
from fragile_weights.common.util import log
from fragile_weights.grad_based import EXPERIMENT_FAMILY
from fragile_weights.grad_based.base.grad_helpers import MaskArtifact
from fragile_weights.grad_based.base.model_adapter import ModelAdapter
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

N_RANDOM_LAUNCHES = 5

LLM_MODELS = [
    "gpt2",
    # "google/gemma3-1b-it",
    # "meta-models/Muse-Glimmer-30B",
    # "Qwen/Qwen3.8-27B",
]
VIT_MODELS = ["facebook/deit-small-patch16-224"]
RESNET_MODELS = ["microsoft/resnet-34"]

GRAD_SCORE_FNS = ["neg_grad_x_w", "abs_grad_x_w"]
DENSE_FRACTIONS = [0.001, 0.01]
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

COMMON_ADAPTER_CONFIG: dict[str, Any] = {
    "filter": "all",
    "device_map": "auto",
    "streaming": False,
    "calib_samples": 8,
    "calib_bs": 1,
    "act_samples": 10,
    "act_bs": 1,
    "act_topk_k": 10,
    "eval_samples": 0,
    "eval_bs": 1,
    "all_grads_on_collection": False,
}

IMAGE_ADAPTER_CONFIG: dict[str, Any] = {
    "streaming": True,
    "dataset": "ILSVRC/imagenet-1k",
    "dataset_split": "validation",
    "image_column": "image",
    "label_column": "label",
}

LLM_ADAPTER_CONFIG: dict[str, Any] = {
    "use_cache": False,
    "calib_max_length": 256,
    "act_max_length": 256,
    "eval_max_length": 256,
    "accuracy_tasks": (),
}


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
        configs[f"mnist__{checkpoint_name}"] = {
            **COMMON_ADAPTER_CONFIG,
            "type": "mnistmlp",
            "model": str(checkpoint_path),
            "dtype": "float32",
            "dataset": "ylecun/mnist",
            "hidden_size": 256,
            "negative_slope": 0.0,
            "seed": seed,
        }
    return configs


def get_llm_configs() -> dict[str, dict[str, Any]]:
    return {
        f"llm__{model_path}": {
            **COMMON_ADAPTER_CONFIG,
            **LLM_ADAPTER_CONFIG,
            "type": "llm",
            "model": model_path,
        }
        for model_path in LLM_MODELS
    }


def get_vit_configs() -> dict[str, dict[str, Any]]:
    return {
        f"vit__{model_path}": {
            **COMMON_ADAPTER_CONFIG,
            **IMAGE_ADAPTER_CONFIG,
            "type": "vit",
            "model": model_path,
        }
        for model_path in VIT_MODELS
    }


def get_resnet_configs() -> dict[str, dict[str, Any]]:
    return {
        f"resnet__{model_path}": {
            **COMMON_ADAPTER_CONFIG,
            **IMAGE_ADAPTER_CONFIG,
            "type": "resnet",
            "model": model_path,
        }
        for model_path in RESNET_MODELS
    }


def get_adapter_configs(args: argparse.Namespace) -> dict[str, dict[str, Any]]:
    """Build the named values used by the adapter-config grid dimension."""
    configs: dict[str, dict[str, Any]] = {}
    for get_configs in (
        get_llm_configs,
        get_vit_configs,
        get_resnet_configs,
    ):
        configs.update(get_configs())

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
        "grad_score_fn": GRAD_SCORE_FNS,
        "schedule": SCHEDULES,
        "dense_fraction_per_iter": MNIST_DENSE_FRACTIONS,
    }


def make_adapter(config: Mapping[str, Any]) -> ModelAdapter:
    adapter_type = str(config["type"])
    log.info(f"making adapter for {adapter_type} with {config}")
    try:
        adapter_class = MODEL_ADAPTER_DICT[adapter_type]
    except KeyError as error:
        raise ValueError(f"unknown model adapter type: {adapter_type!r}") from error
    return adapter_class.from_config(config)


def dense_experiment(
    adapter_config: Mapping[str, Any],
    *,
    grad_score_fn: str,
    dense_fraction_per_iter: float,
    iterations: int,
) -> Path:
    """Run a dense removal and compare its mask with control masks."""
    seed = int(adapter_config.get("seed", 0))
    torch.manual_seed(seed)
    experiment_config = FragileWeightsConfig(
        iterations=iterations,
        sparse_k_per_iter=0,
        dense_fraction_per_iter=dense_fraction_per_iter,
        score=grad_score_fn,
        seed=seed,
        save_mask_artifact=True,
    )

    additional_meta = dict(adapter_config)
    launch_config = {**additional_meta, **asdict(experiment_config)}
    out_dir = RESULTS_DIR / EXPERIMENT_FAMILY / "dense_masks"
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = out_dir / make_default_res_fname(launch_config)
    result = FragileWeightsLaunchResult.load_completed(result_path, iterations)
    if result is not None:
        log.info("reusing completed dense-mask experiment: %s", result_path)
    else:
        if result_path.exists():
            log.info("restarting incomplete dense-mask experiment: %s", result_path)
        adapter = make_adapter(adapter_config)
        run_simple_fragile_weights(
            adapter,
            experiment_config,
            result_path=result_path,
            additional_meta=additional_meta,
        )
        del adapter

    result = FragileWeightsLaunchResult.model_validate_json(result_path.read_text())
    mask_artifact_ref = result.history[-1].dense_removed_params
    if mask_artifact_ref is None:
        raise ValueError("no mask artifact found in the dense experiment result")
    if mask_artifact_ref.directory is None:
        raise ValueError("mask artifact has no directory; cannot reload masks")
    mask_artifact = MaskArtifact.load(mask_artifact_ref.directory)

    controls = [("inverse", True, None)] + [
        (variant, inverse, random_seed)
        for variant, inverse in (("random", False), ("random_inverse", True))
        for random_seed in range(N_RANDOM_LAUNCHES)
    ]
    for variant, inverse, random_seed in controls:
        suffix = variant if random_seed is None else f"{variant}_{random_seed}"
        path = result_path.with_name(f"{result_path.stem}__{suffix}.json")
        if path.exists():
            log.info("skipping completed mask control: %s", path)
            continue

        log.info("applying %s mask", suffix)
        if random_seed is not None:
            torch.manual_seed(random_seed)
        control_adapter = make_adapter(adapter_config)
        if random_seed is None:
            param_stats = mask_artifact.apply(
                control_adapter.target_model, inverse=inverse
            )
        else:
            param_stats = mask_artifact.randomized_apply(
                control_adapter.target_model, inverse=inverse, seed=random_seed
            )

        control_result = copy.deepcopy(result)
        control_result.config["seed"] = seed if random_seed is None else random_seed
        control_result.config["mask_variant"] = variant
        last_iteration = control_result.history[-1]
        last_iteration.act_collector = control_adapter.collect_topk_act()
        last_iteration.rm_param_stats = param_stats
        last_iteration.eval_result = control_adapter.evaluate()
        util.write_json(control_result.model_dump(mode="json"), path)
        del control_adapter

    return result_path


def dense_experiment_from_grid(experiment_info: dict[str, Any]) -> None:
    params = experiment_info["experiment_params"]
    adapter_config = params["adapter_config"]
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
        grad_score_fn=str(params["grad_score_fn"]),
        dense_fraction_per_iter=dense_fraction,
        iterations=int(schedule["iterations"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--add-mnist", action="store_true")
    parser.add_argument(
        "--device-map", choices=["cuda", "auto", "cpu", "mps"], default="auto"
    )
    parser.add_argument(
        "--dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16"
    )
    parser.add_argument("--streaming-cache-rounding", type=int, default=1000)
    args = parser.parse_args()

    COMMON_ADAPTER_CONFIG["device_map"] = args.device_map
    COMMON_ADAPTER_CONFIG["dtype"] = args.dtype
    COMMON_ADAPTER_CONFIG["streaming_cache_rounding"] = args.streaming_cache_rounding

    params_grid = make_params_grid(get_adapter_configs(args))
    util.grid_search_named(params_grid, dense_experiment_from_grid)


if __name__ == "__main__":
    main()
