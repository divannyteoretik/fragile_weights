from __future__ import annotations

import copy
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from fragile_weights import RESULTS_DIR
from fragile_weights.common import llm_util, util
from fragile_weights.common.dataloader_params import LLMDataloaderParams
from fragile_weights.common.util import log
from fragile_weights.grad_based import EXPERIMENT_FAMILY
from fragile_weights.grad_based.act_helpers import ActivationTopKCollector
from fragile_weights.grad_based.grad_helpers import MaskArtifact, ParameterRemovalInfo
from fragile_weights.grad_based.llm_adapter import (
    LLMModelAdapter,
    LLMModelAdapterConfig,
)
from fragile_weights.grad_based.parameter_filters import FILTERS
from fragile_weights.grad_based.run_simple_fragile_weights import (
    FragileWeightsConfig,
    FragileWeightsLaunchResult,
    make_default_res_fname,
    run_simple_fragile_weights,
)

N_RANDOM_LAUNCHES = 5

CALIB_dataloader_params = LLMDataloaderParams(
    path="codeparrot/codeparrot-clean-valid",
    column="content",
    split="train",
    offset=0,
    n_samples=8,
    max_length=256,
    batch_size=1,
)
ACT_dataloader_params = LLMDataloaderParams(
    path="codeparrot/codeparrot-clean-valid",
    column="content",
    split="train",
    offset=2_000,
    n_samples=10,
    max_length=256,
    batch_size=1,
)

MODELS_ARR = [
    "gpt2",
    # "google/gemma3-1b-it",
    # "meta-models/Muse-Glimmer-30B",
    # "Qwen/Qwen3.8-27B",
]

GRAD_SCORE_FN_ARR = [
    "neg_grad_x_w",
    "abs_grad_x_w",
]

SCHEDULES = {
    "single": {"n_iters": 1, "fraction_per_iter": 0.001},
}

PARAMS_GRID = {
    "model": MODELS_ARR,
    "grad_score_fn": GRAD_SCORE_FN_ARR,
    "schedule": SCHEDULES,
}


def _make_adapter(model: nn.Module) -> LLMModelAdapter:
    return LLMModelAdapter(
        model,
        FILTERS["all"],
        LLMModelAdapterConfig(
            act_dataloader_params=ACT_dataloader_params,
            calib_dataloader_params=CALIB_dataloader_params,
            eval_dataloader_params=(),
            accuracy_tasks=(),
            act_topk_k=10,
            all_grads_on_collection=False,
        ),
    )


def dense_experiment(
    model_path: str,
    grad_score_fn: str,
    fraction_per_iter: float,
    n_iters: int,
    inverse: bool = False,
) -> None:
    seed = 0
    torch.manual_seed(seed)
    experiment_config = FragileWeightsConfig(
        iterations=n_iters,
        sparse_k_per_iter=0,
        dense_fraction_per_iter=fraction_per_iter,
        score=grad_score_fn,
        seed=seed,
        save_mask_artifact=True,
    )

    additional_meta = {
        "model": model_path,
        "dtype": "bfloat16",
        "device_map": "auto",
        "use_cache": False,
        "filter": "all",
        "seed": seed,
    }

    launch_config = {**additional_meta, **asdict(experiment_config)}
    out_dir = RESULTS_DIR / EXPERIMENT_FAMILY
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / make_default_res_fname(launch_config)

    adapter = _make_adapter(llm_util.load_model(additional_meta))
    run_simple_fragile_weights(
        adapter,
        experiment_config,
        result_path=res_path,
        additional_meta=additional_meta,
    )

    res_fst = FragileWeightsLaunchResult.model_validate_json(res_path.read_text())
    mask_artifact_ref = res_fst.history[-1].dense_removed_params
    if mask_artifact_ref is None:
        raise ValueError("No mask artifact found")
    if mask_artifact_ref.directory is None:
        raise ValueError("Mask artifact has no directory; cannot reload masks")
    mask_artifact = MaskArtifact.load(mask_artifact_ref.directory)

    def write_updated_result(
        act_collector: ActivationTopKCollector | None,
        param_stats: ParameterRemovalInfo,
        path: Path,
        *,
        result_seed: int | None = None,
    ) -> None:
        result = copy.deepcopy(res_fst)
        if result_seed is not None:
            result.config["seed"] = result_seed
        result.history[-1].act_collector = act_collector
        result.history[-1].rm_param_stats = param_stats
        util.write_json(result.model_dump(mode="json"), path)

    log.info("=" * 100)
    log.info("applying inverse mask")
    inverse_adapter = _make_adapter(llm_util.load_model(additional_meta))
    inverse_param_stats = mask_artifact.apply(
        inverse_adapter.target_model,
        inverse=True,
    )
    inverse_act_collector = inverse_adapter.collect_topk_act()
    path_inverse = res_path.with_name(f"{res_path.stem}__inverse.json")
    write_updated_result(inverse_act_collector, inverse_param_stats, path_inverse)

    log.info("=" * 100)
    log.info("applying random masks")
    random_suffix = "random_inverse" if inverse else "random"
    for random_seed in range(N_RANDOM_LAUNCHES):
        torch.manual_seed(random_seed)
        random_adapter = _make_adapter(llm_util.load_model(additional_meta))
        param_stats = mask_artifact.randomized_apply(
            random_adapter.target_model,
            inverse=inverse,
            seed=random_seed,
        )
        act_collector = random_adapter.collect_topk_act()
        path_random = res_path.with_name(
            f"{res_path.stem}__{random_suffix}_{random_seed}.json"
        )
        write_updated_result(
            act_collector,
            param_stats,
            path_random,
            result_seed=random_seed,
        )


def dense_experiment_from_grid(experiment_info: dict[str, Any]) -> None:
    experiment_params = experiment_info["experiment_params"]
    schedule = experiment_params["schedule"]
    dense_experiment(
        model_path=experiment_params["model"],
        grad_score_fn=experiment_params["grad_score_fn"],
        fraction_per_iter=schedule["fraction_per_iter"],
        n_iters=schedule["n_iters"],
        inverse=bool(experiment_params.get("inverse", False)),
    )


def main() -> None:
    util.grid_search_named(PARAMS_GRID, dense_experiment_from_grid)


if __name__ == "__main__":
    main()
