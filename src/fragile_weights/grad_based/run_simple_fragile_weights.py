"""Minimal fragile-weight search:
- collection of gradients and computation of scores
- collection of activations
- sparse/dense top-k zeroing
- evaluation
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from pydantic import BaseModel

from fragile_weights import RESULTS_DIR
from fragile_weights.common import llm_util, util
from fragile_weights.common.util import log
from fragile_weights.config.dataset_configs import LLM_EVAL_ACC_TASKS
from fragile_weights.grad_based import EXPERIMENT_FAMILY
from fragile_weights.grad_based.act_helpers import ActivationTopKCollector
from fragile_weights.grad_based.grad_helpers import (
    MaskArtifact,
    ParameterRemovalInfo,
    WeightInfo,
    apply_global_topk_masks,
    apply_sparse_removals,
    get_sparse_param_removal_info,
    make_dense_global_topk_mask_generator,
    select_sparse_global_topk,
)
from fragile_weights.grad_based.grad_score_fn import GRAD_SCORE_FN
from fragile_weights.grad_based.llm_adapter import (
    LLMModelAdapter,
    LLMModelAdapterConfig,
)
from fragile_weights.grad_based.model_adapter import ModelAdapter
from fragile_weights.grad_based.parameter_filters import ParamFilter


class FragileWeightsIterationResult(BaseModel):
    iteration: int

    sparse_removed_params: list[WeightInfo] | None
    dense_removed_params: MaskArtifact | None

    act_collector: ActivationTopKCollector | None
    rm_param_stats: ParameterRemovalInfo | None

    eval_result: dict[str, Any] | None

    def short_summary(self) -> str:
        total_removed = (
            sum(info.n_removed for info in self.rm_param_stats.rm_info.values())
            if self.rm_param_stats is not None
            else 0
        )
        summary = f"removed {total_removed} params"
        if self.act_collector is not None:
            topk_act = self.act_collector.get_topk_global()
            summary += f", topk act: {topk_act}"
        return summary


class FragileWeightsLaunchResult(BaseModel):
    config: dict[str, Any]
    history: list[FragileWeightsIterationResult]


# at least one of sparse_k_per_iter or dense_fraction_per_iter must be set
@dataclass(frozen=True)
class FragileWeightsConfig:
    iterations: int = 10
    sparse_k_per_iter: int = 0
    dense_fraction_per_iter: float = 0.0
    dense_relative_to_target_model: bool = False
    save_mask_artifact: bool = False
    score: str = "neg_grad_x_w"
    score_chunk_size: int = 4_000_000
    seed: int = 0

    @classmethod
    def from_config(cls, config: Mapping[str, Any] | object) -> "FragileWeightsConfig":
        values = util.config_to_dict(config)
        return util.dataclass_from_config(cls, values)

    def __post_init__(self) -> None:
        if self.iterations < 1:
            raise ValueError("iterations must be positive")

        if self.sparse_k_per_iter > 0 and self.dense_fraction_per_iter > 0:
            raise ValueError(
                "sparse_k_per_iter and dense_fraction_per_iter cannot both be set"
            )
        if self.sparse_k_per_iter < 1 and self.dense_fraction_per_iter <= 0:
            raise ValueError(
                "sparse_k_per_iter or dense_fraction_per_iter must be positive"
            )
        if self.dense_fraction_per_iter < 0:
            raise ValueError("dense_fraction_per_iter cannot be negative")
        if self.score not in GRAD_SCORE_FN:
            raise ValueError(f"unknown gradient score function: {self.score}")
        if self.score_chunk_size < 1:
            raise ValueError("score_chunk_size must be positive")


def dict_hash(a_dict: dict[str, Any], hash_len: int = 16) -> str:
    a_dict = util.convert_to_serializable(a_dict)
    dict_str = json.dumps(a_dict, sort_keys=True)
    dict_hash = hashlib.sha256(dict_str.encode()).hexdigest()
    return dict_hash[:hash_len]


def experiment_dict_hash(config: dict[str, Any]) -> str:
    config_no_seed = config.copy()
    del config_no_seed["seed"]
    return dict_hash(config_no_seed)


def make_default_res_fname(config: dict[str, Any]) -> str:
    hash = experiment_dict_hash(config)
    res_name = f"{hash}__"

    res_name += config["model"].split("/")[-1]

    if config.get("dense_fraction_per_iter", 0) > 0:
        rm_fraction = config["dense_fraction_per_iter"]
        res_name += f"__dense_{rm_fraction:.04f}"
    elif config.get("sparse_k_per_iter", 0) > 0:
        rm_per_iter = config["sparse_k_per_iter"]
        res_name += f"__sparse_{rm_per_iter:04d}"
    else:
        raise ValueError("no removal mode specified")

    filter_name = config["filter"]
    res_name += f"__filter_{filter_name}"

    n_iters = config["iterations"]
    res_name += f"__n_iters_{n_iters:04d}"

    res_name += f"__seed_{config['seed']}"
    res_name += ".json"
    return res_name


def run_simple_fragile_weights(
    adapter: ModelAdapter,
    experiment_config: FragileWeightsConfig,
    *,
    result_path: Path,
    additional_meta: Mapping[str, Any] | None = None,
) -> Path:
    """Run the modality-independent fragile-weight search."""

    log.info(f"experiment_config: {experiment_config}")
    log.info(f"adapter: {adapter}")
    log.info(f"additional_meta: {additional_meta}")
    torch.manual_seed(experiment_config.seed)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    target_model = adapter.target_model
    parameter_names = adapter.parameter_names
    parameters = dict(target_model.named_parameters())
    n_kept_elements = sum(parameters[name].numel() for name in parameter_names)
    n_total_elements = sum(parameter.numel() for parameter in parameters.values())

    log.info("=" * 100)
    log.info(
        "scope: tensors=%d elements=%d total_elements=%d fraction=%.2f",
        len(parameter_names),
        n_kept_elements,
        n_total_elements,
        n_kept_elements / n_total_elements,
    )
    log.info("=" * 100)

    launch_config = dict(additional_meta or {})
    launch_config.update(asdict(experiment_config))
    launch_result = FragileWeightsLaunchResult(config=launch_config, history=[])
    launch_result.history.append(
        FragileWeightsIterationResult(
            iteration=0,
            sparse_removed_params=None,
            dense_removed_params=None,
            rm_param_stats=None,
            act_collector=adapter.collect_topk_act(),
            eval_result=adapter.evaluate(),
        )
    )
    util.write_json(launch_result.model_dump(mode="json"), result_path)

    exp_hash = experiment_dict_hash(launch_config)
    already_removed: dict[str, set[int]] = {}
    for iteration in range(1, experiment_config.iterations + 1):
        sparse_removed_params = None
        dense_removed_params = None

        adapter.collect_grads()

        if experiment_config.dense_fraction_per_iter > 0:
            k_dense = round(experiment_config.dense_fraction_per_iter * n_kept_elements)
            if experiment_config.dense_relative_to_target_model:
                k_dense = round(
                    experiment_config.dense_fraction_per_iter * n_total_elements
                )
            if k_dense < 1:
                raise ValueError(
                    "dense_fraction_per_iter selects zero target parameters"
                )
            mask_iterator = make_dense_global_topk_mask_generator(
                target_model,
                parameter_names=parameter_names,
                score_fn=GRAD_SCORE_FN[experiment_config.score],
                k=k_dense,
                select="remove",
                chunk_size=experiment_config.score_chunk_size,
            )

            save_dir = None
            if experiment_config.save_mask_artifact:
                save_dir = (
                    result_path.parent / f"{exp_hash}__mask_artifact_{iteration:04d}"
                )

            mask_result = apply_global_topk_masks(
                target_model,
                mask_iterator,
                mask_artifact_save_dir=save_dir,
            )
            rm_param_stats = mask_result.parameter_removal_info
            dense_removed_params = (
                mask_result.mask_artifact if save_dir is not None else None
            )
        else:
            sparse_removed_params = select_sparse_global_topk(
                target_model,
                parameter_names,
                GRAD_SCORE_FN[experiment_config.score],
                k=experiment_config.sparse_k_per_iter,
                already_removed=already_removed,
                chunk_size=experiment_config.score_chunk_size,
            )
            apply_sparse_removals(target_model, sparse_removed_params, already_removed)
            rm_param_stats = get_sparse_param_removal_info(sparse_removed_params)

        target_model.zero_grad(set_to_none=True)
        nth_iter = FragileWeightsIterationResult(
            iteration=iteration,
            sparse_removed_params=sparse_removed_params,
            dense_removed_params=dense_removed_params,
            rm_param_stats=rm_param_stats,
            act_collector=adapter.collect_topk_act(),
            eval_result=adapter.evaluate(),
        )

        log.info("=" * 100)
        log.info("iteration %d results:", iteration)
        log.info("simple result=%s", nth_iter.short_summary())
        log.info("=" * 100)
        launch_result.history.append(nth_iter)
        util.write_json(launch_result.model_dump(mode="json"), result_path)

    return result_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)

    parser.add_argument(
        "--dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16"
    )
    parser.add_argument(
        "--device-map", choices=["cuda", "auto", "cpu", "mps"], default="auto"
    )

    # set act-samples to 0 to disable large activation collection
    parser.add_argument("--act-samples", type=int, default=10)
    parser.add_argument("--act-max-length", type=int, default=256)
    parser.add_argument("--act-bs", type=int, default=1)
    parser.add_argument("--act-topk-k", type=int, default=10)

    parser.add_argument("--calib-samples", type=int, default=8)
    parser.add_argument("--calib-max-length", type=int, default=256)
    parser.add_argument("--calib-bs", type=int, default=1)

    # If set, gradients are collected on the entire adapter target model;
    # otherwise, only parameters selected by the filter require gradients.
    parser.add_argument("--all-grads-on-collection", action="store_true")

    parser.add_argument("--use-cache", action="store_true")

    parser.add_argument("--eval-samples", type=int, default=25)
    parser.add_argument("--eval-max-length", type=int, default=256)
    parser.add_argument("--eval-bs", type=int, default=1)

    parser.add_argument("--filter", default="all")

    # custom filter; set if you want to control the filter manually
    parser.add_argument("--filter-inverse", action="store_true")
    parser.add_argument("--filter-regex", default=None)
    parser.add_argument(
        "--filter-roles", default=""
    )  # norm, embedding, conv, linear, other

    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--sparse-k-per-iter", type=int, default=1)
    parser.add_argument(
        "--score", choices=sorted(GRAD_SCORE_FN), default="neg_grad_x_w"
    )
    parser.add_argument("--score-chunk-size", type=int, default=4_000_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--accuracy-tasks", nargs="*", default=LLM_EVAL_ACC_TASKS)

    # if set, we modify k% of the selected weights that have the highest score values
    parser.add_argument("--dense-fraction-per-iter", type=float, default=0.0)
    parser.add_argument("--dense-relative-to-whole-model", action="store_true")

    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR / EXPERIMENT_FAMILY)

    parser.add_argument("--out-file", type=Path, default=None)

    parser.add_argument("--save-mask-artifact", action="store_true")

    args = parser.parse_args()

    # if we set dense mode, unset default sparse mode
    if args.dense_fraction_per_iter > 0:
        args.sparse_k_per_iter = 0

    full_config = util.config_to_dict(args)

    experiment_config = FragileWeightsConfig.from_config(full_config)

    res_fname = args.out_file
    if res_fname is None:
        res_fname = make_default_res_fname(vars(args))

    args.out_dir.mkdir(parents=True, exist_ok=True)

    res_path = args.out_dir / res_fname
    log.info("=" * 100)
    log.info(f"results path: {res_path}")
    log.info("=" * 100)

    torch.manual_seed(args.seed)

    # TODO: add '--deterministic'
    # move deterministic settings to run_simple_fragile_weights
    # torch.cuda.manual_seed_all(args.seed)
    # torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = False
    # torch.use_deterministic_algorithms(True)

    # torch.backends.cuda.enable_flash_sdp(False)
    # torch.backends.cuda.enable_mem_efficient_sdp(False)
    # torch.backends.cuda.enable_math_sdp(True)

    param_filter = ParamFilter.from_config(args)

    log.info("creating model")
    model = llm_util.load_model(args)
    adapter_config = LLMModelAdapterConfig.from_config(args)
    adapter: ModelAdapter = LLMModelAdapter(model, param_filter, adapter_config)

    run_simple_fragile_weights(
        adapter,
        experiment_config,
        result_path=res_path,
        additional_meta=dict(full_config),
    )


if __name__ == "__main__":
    main()
