"""It's an exploratory script: we train MNIST MLP with different lr and optimizers
and see how max activations compare on same accuracies with different params
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import torch

from fragile_weights import RESULTS_DIR, project_relative_path
from fragile_weights.common import util
from fragile_weights.config.dataset_configs import (
    MNISTMLP_ACT_PARAMS,
    MNISTMLP_CALIB_PARAMS,
    MNISTMLP_EVAL_PARAMS,
)
from fragile_weights.grad_based import EXPERIMENT_FAMILY
from fragile_weights.grad_based.base.parameter_filters import FILTERS
from fragile_weights.grad_based.run_simple_fragile_weights import (
    FragileWeightsConfig,
    make_default_res_fname,
    run_simple_fragile_weights,
)

from .mnistmlp_adapter import (
    MNISTMLPModelAdapter,
    MNISTMLPModelAdapterConfig,
    mnist_mlp_transform,
)
from .mnistmlp_model import (
    CHECKPOINT_ACCURACIES,
    get_device,
    load_from_checkpoint,
    train_model,
)

SEEDS = list(range(5))
CHECKPOINT_DIR = RESULTS_DIR / EXPERIMENT_FAMILY / "mnist_checkpoints"
EXPERIMENT_DIR = RESULTS_DIR / EXPERIMENT_FAMILY / "mnist"

TRAINING_GRID = {
    "optimizer": {
        "adam": torch.optim.Adam,
        "sgd": torch.optim.SGD,
    },
    "lr": [0.01, 0.001, 0.0001],
    "seed": SEEDS,
    "checkpoint_accuracies": [0.70, 0.80, 0.90],
}


def run_checkpoint_experiment(
    checkpoint_path: Path, checkpoint_name: str, seed: int
) -> Path:
    """Remove one sparse weight per iteration for 1,000 iterations."""
    model = load_from_checkpoint(checkpoint_path)
    adapter_config = MNISTMLPModelAdapterConfig(
        calib_dataloader_params=replace(MNISTMLP_CALIB_PARAMS, batch_size=64),
        act_dataloader_params=replace(MNISTMLP_ACT_PARAMS, batch_size=64),
        eval_dataloader_params=replace(MNISTMLP_EVAL_PARAMS, batch_size=256),
        act_topk_k=10,
        all_grads_on_collection=True,
    )
    adapter = MNISTMLPModelAdapter.from_model_and_transform(
        model,
        FILTERS["all"],
        adapter_config,
        mnist_mlp_transform,
    )
    experiment_config = FragileWeightsConfig(
        # iterations=1_000,
        iterations=1,
        dense_fraction_per_iter=0.05,
        score="neg_grad_x_w",
        seed=seed,
    )
    additional_meta = {
        "model": project_relative_path(checkpoint_path),
        "checkpoint_name": checkpoint_name,
        "dataset": "ylecun/mnist",
        "dtype": "float32",
        "device_map": str(get_device()),
        "filter": "all",
        "seed": seed,
    }
    launch_config = {**additional_meta, **asdict(experiment_config)}
    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)
    result_path = EXPERIMENT_DIR / make_default_res_fname(launch_config)
    return run_simple_fragile_weights(
        adapter,
        experiment_config,
        result_path=result_path,
        additional_meta=additional_meta,
    )


def train_from_grid(
    train_grid: dict[str, Any],
    *,
    checkpoint_accuracies: Sequence[float] = CHECKPOINT_ACCURACIES,
) -> dict[str, tuple[Path, int]]:
    checkpoint_grid: dict[str, tuple[Path, int]] = {}

    def train_fn(experiment_info: dict[str, Any]) -> None:
        params = experiment_info["experiment_params"]
        names = experiment_info["experiment_params_names"]
        seed = int(params["seed"])
        run_name = f"optimizer_{names['optimizer']}__lr_{names['lr']}__seed_{seed}"
        paths = train_model(
            CHECKPOINT_DIR / run_name,
            optimizer=params["optimizer"],
            lr=float(params["lr"]),
            checkpoint_at_acc=checkpoint_accuracies,
            seed=seed,
        )
        for path in paths:
            checkpoint_grid[f"{run_name}__{path.stem}"] = (path, seed)

    util.grid_search_named(train_grid, train_fn)
    return checkpoint_grid


def main() -> None:
    # for checkpoints at 0.8, 0.9, 0.95, and the last checkpoint
    # for adam, sgd
    # for lr=0.01, 0.001, 0.0001
    # train model, save checkpoints

    # then, for each saved checkpoint, load the model and create MNISTMLPModelAdapter
    # and run the fragile weights experiment: remove 1000 weights in sparse mode,
    # 1 per iter

    checkpoint_grid = train_from_grid(TRAINING_GRID)

    def fragile_from_grid(experiment_info: dict[str, Any]) -> None:
        params = experiment_info["experiment_params"]
        names = experiment_info["experiment_params_names"]
        checkpoint_path, seed = params["checkpoint"]
        run_checkpoint_experiment(checkpoint_path, names["checkpoint"], seed=seed)

    util.grid_search_named({"checkpoint": checkpoint_grid}, fragile_from_grid)


if __name__ == "__main__":
    main()
