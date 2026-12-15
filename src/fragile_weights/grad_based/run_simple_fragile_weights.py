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
from typing import Any, Callable

import torch
from transformers import set_seed

from fragile_weights import project_relative_path
from fragile_weights.common import util
from fragile_weights.common.util import log
from fragile_weights.grad_based import EXPERIMENT_FAMILY
from fragile_weights.grad_based.add_args_dict import ADD_ARGS_DICT
from fragile_weights.grad_based.base.grad_helpers import (
    ParameterRemovalInfo,
    SingleParameterRemovalInfo,
    apply_global_topk_masks,
    apply_sparse_removals,
    get_sparse_param_removal_info,
    make_dense_global_topk_mask_generator,
    select_sparse_global_topk,
)
from fragile_weights.grad_based.base.grad_score_fn import (
    GRAD_SCORE_FN,
    GRAD_SCORE_REQUIRES_GRAD,
)
from fragile_weights.grad_based.base.model_adapter import ModelAdapter
from fragile_weights.grad_based.base.parameter_filters import get_parameter_infos
from fragile_weights.grad_based.dataset_config import materialize_dataset_config
from fragile_weights.grad_based.model_adapter_dict import MODEL_ADAPTER_DICT
from fragile_weights.grad_based.results import (
    FragileWeightsIterationResult,
    FragileWeightsLaunchResult,
)


# at least one of sparse_k_per_iter or dense_fraction_per_iter must be set
@dataclass(frozen=True)
class FragileWeightsConfig:
    iterations: int = 10
    sparse_k_per_iter: int = 0
    dense_fraction_per_iter: float = 0.0
    dense_relative_to_whole_model: bool = False
    save_mask_artifact: bool = False
    score: str = "neg_grad_x_w"
    score_chunk_size: int = 4_000_000
    is_deterministic: bool = False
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


_EXPERIMENT_HASH_EXCLUDED_KEYS = frozenset(
    {
        "datasets_config",
        "device_map",
        "out_dir",
        "out_file",
        "print_filename_only",
        "seed",
        "streaming_cache_dir",
        "streaming_cache_rounding",
    }
)
_RESULT_CONFIG_EXCLUDED_KEYS = frozenset(
    {"datasets_config", "out_dir", "out_file", "print_filename_only"}
)
_RESULT_CONFIG_PATH_KEYS = frozenset(
    {"dataset", "model", "path", "streaming_cache_dir"}
)


def _normalize_config_paths(config: Mapping[str, Any]) -> dict[str, Any]:
    """Return a config with project-local filesystem paths made portable."""

    def normalize(value: Any, key: str | None = None) -> Any:
        if key in _RESULT_CONFIG_PATH_KEYS and (
            isinstance(value, Path)
            or (isinstance(value, str) and Path(value).is_absolute())
        ):
            return project_relative_path(value)
        if isinstance(value, Mapping):
            return {
                child_key: normalize(child, str(child_key))
                for child_key, child in value.items()
            }
        if isinstance(value, list):
            return [normalize(child) for child in value]
        if isinstance(value, tuple):
            return tuple(normalize(child) for child in value)
        return value

    return normalize(config)


def _without_hash_excluded_fields(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            key: _without_hash_excluded_fields(child)
            for key, child in value.items()
            if key not in _EXPERIMENT_HASH_EXCLUDED_KEYS
        }
    if isinstance(value, list):
        return [_without_hash_excluded_fields(child) for child in value]
    if isinstance(value, tuple):
        return tuple(_without_hash_excluded_fields(child) for child in value)
    return value


def experiment_dict_hash(config: Mapping[str, Any]) -> str:
    """Hash experiment-defining fields, excluding operational settings."""
    config_for_hash = _without_hash_excluded_fields(config)
    return dict_hash(_normalize_config_paths(config_for_hash))


def make_result_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Keep experiment inputs only and serialize filesystem paths portably."""
    return _normalize_config_paths(
        {
            key: value
            for key, value in config.items()
            if key not in _RESULT_CONFIG_EXCLUDED_KEYS
        }
    )


def make_default_res_fname(config: dict[str, Any]) -> str:
    res_name = config["model"].split("/")[-1]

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

    res_name += f"__seed_{config['seed']}__"

    hash = experiment_dict_hash(config)
    res_name += f"{hash}"

    res_name += ".json"
    return res_name


IterationFn = Callable[..., FragileWeightsIterationResult]


def new_fragile_weights_iteration(
    adapter: ModelAdapter,
    iteration: int,
    experiment_config: FragileWeightsConfig,
    **kwargs: Any,
) -> FragileWeightsIterationResult:
    target_model = adapter.target_model
    parameter_names = adapter.parameter_names
    parameters = dict(target_model.named_parameters())
    n_kept_elements = sum(parameters[name].numel() for name in parameter_names)
    n_total_elements = sum(parameter.numel() for parameter in parameters.values())
    result_path = kwargs.get("result_path")
    sparse_removed_params = None
    dense_removed_params = None

    gradient_required = GRAD_SCORE_REQUIRES_GRAD[experiment_config.score]
    if gradient_required:
        adapter.collect_grads()

    target_model = adapter.target_model

    if experiment_config.dense_fraction_per_iter > 0:
        k_dense = round(experiment_config.dense_fraction_per_iter * n_kept_elements)
        if experiment_config.dense_relative_to_whole_model:
            k_dense = round(
                experiment_config.dense_fraction_per_iter * n_total_elements
            )
        if k_dense < 1:
            raise ValueError("dense_fraction_per_iter selects zero target parameters")
        mask_iterator = make_dense_global_topk_mask_generator(
            target_model,
            parameter_names=parameter_names,
            score_fn=GRAD_SCORE_FN[experiment_config.score],
            k=k_dense,
            select="remove",
            chunk_size=experiment_config.score_chunk_size,
            gradient_required=gradient_required,
        )

        save_dir = None
        if experiment_config.save_mask_artifact:
            if not isinstance(result_path, Path):
                raise ValueError("result_path is required to save mask artifacts")
            result_basename = result_path.name
            if result_basename.endswith(".json.zst"):
                result_basename = result_basename.removesuffix(".json.zst")
            else:
                result_basename = result_basename.removesuffix(".json")
            save_dir = result_path.parent / (f"{result_basename}__mask_{iteration:04d}")

        mask_result = apply_global_topk_masks(
            target_model,
            mask_iterator,
            mask_artifact_save_dir=save_dir,
        )
        rm_param_stats = mask_result.parameter_removal_info
        dense_removed_params = (
            mask_result.mask_artifact.model_copy(
                update={"directory": project_relative_path(save_dir)}
            )
            if save_dir is not None
            else None
        )
    else:
        sparse_removed_params = select_sparse_global_topk(
            target_model,
            parameter_names,
            GRAD_SCORE_FN[experiment_config.score],
            k=experiment_config.sparse_k_per_iter,
            chunk_size=experiment_config.score_chunk_size,
            gradient_required=gradient_required,
        )
        apply_sparse_removals(target_model, sparse_removed_params)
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
    return nth_iter


def run_fragile_weight_iterations(
    adapter: ModelAdapter,
    experiment_config: FragileWeightsConfig,
    iteration_fn: IterationFn,
    *,
    launch_config: Mapping[str, Any],
    result_path: Path | None = None,  # None is used only in tests
    collect_baseline_activations: bool = True,
    **iteration_kwargs: Any,
) -> FragileWeightsLaunchResult:
    """Run baseline and per-iteration evaluation around a removal callback."""
    set_seed(experiment_config.seed)
    if experiment_config.is_deterministic:
        torch.use_deterministic_algorithms(True)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(experiment_config.seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)

    util.log.info("=" * 100)
    util.log.info("results path: %s", result_path)
    util.log.info("=" * 100)
    if result_path is not None:
        result_path.parent.mkdir(parents=True, exist_ok=True)

    target_model = adapter.target_model
    parameter_names = adapter.parameter_names
    parameters = dict(target_model.named_parameters())
    n_kept_elements = sum(parameters[name].numel() for name in parameter_names)
    n_total_elements = sum(parameter.numel() for parameter in parameters.values())
    log.info("=" * 100)
    log.info(
        "scope: tensors=%d elements=%d total_elements=%d fraction=%.4f",
        len(parameter_names),
        n_kept_elements,
        n_total_elements,
        n_kept_elements / n_total_elements,
    )
    log.info("=" * 100)

    result = FragileWeightsLaunchResult(
        config=dict(launch_config),
        selected_parameter_names=list(parameter_names),
        history=[],
    )
    zeroth_eval = adapter.evaluate()
    parameter_infos = get_parameter_infos(target_model)
    zeroth_rm_stats = ParameterRemovalInfo(
        rm_info={
            name: SingleParameterRemovalInfo(
                parameter_info=parameter_info,
                n_removed=0,
            )
            for name, parameter_info in parameter_infos.items()
        }
    )
    log.info("baseline eval: %s", zeroth_eval)
    result.history.append(
        FragileWeightsIterationResult(
            iteration=0,
            sparse_removed_params=None,
            dense_removed_params=None,
            rm_param_stats=zeroth_rm_stats,
            act_collector=(
                adapter.collect_topk_act() if collect_baseline_activations else None
            ),
            eval_result=zeroth_eval,
        )
    )
    if result_path is not None:
        util.write_json(result.model_dump(mode="json"), result_path)

    for iteration in range(1, experiment_config.iterations + 1):
        nth_iter = iteration_fn(
            adapter,
            iteration,
            experiment_config,
            result_path=result_path,
            **iteration_kwargs,
        )
        log.info("=" * 100)
        log.info("iteration %d results:", iteration)
        log.info("result=%s", nth_iter.short_summary())
        log.info("=" * 100)
        result.history.append(nth_iter)
        if result_path is not None:
            util.write_json(result.model_dump(mode="json"), result_path)

    return result


def run_simple_fragile_weights(
    adapter: ModelAdapter,
    experiment_config: FragileWeightsConfig,
    *,
    result_path: Path,
    additional_meta: Mapping[str, Any] | None = None,
) -> Path:
    """Run the modality-independent fragile-weight search."""
    log.info("experiment_config: %s", experiment_config)
    log.info("adapter: %s", adapter)
    log.info("additional_meta: %s", additional_meta)

    launch_config = make_result_config(additional_meta or {})
    launch_config.update(asdict(experiment_config))
    run_fragile_weight_iterations(
        adapter,
        experiment_config,
        new_fragile_weights_iteration,
        launch_config=launch_config,
        result_path=result_path,
    )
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
    parser.add_argument("--streaming", action="store_true")
    parser.add_argument(
        "--streaming-cache-dir", type=Path, default=Path(".dataset_cache")
    )
    parser.add_argument("--streaming-cache-rounding", type=int, default=1000)
    parser.add_argument(
        "--datasets-config",
        type=Path,
        help="JSON or JSON.zst file with calibration/activation/evaluation datasets",
    )

    parser.add_argument("--mode", choices=sorted(MODEL_ADAPTER_DICT), default="llm")

    # set act-samples to 0 to disable large activation collection
    parser.add_argument("--act-samples", type=int, default=10)
    parser.add_argument("--act-bs", type=int, default=1)
    parser.add_argument("--act-topk-k", type=int, default=10)

    parser.add_argument("--calib-samples", type=int, default=8)
    parser.add_argument("--calib-bs", type=int, default=1)

    # If set, gradients are collected on the entire adapter target model;
    # otherwise, only parameters selected by the filter require gradients.
    parser.add_argument("--all-grads-on-collection", action="store_true")

    parser.add_argument("--eval-samples", type=int, default=25)
    parser.add_argument("--eval-bs", type=int, default=1)

    parser.add_argument("--filter", default="all")
    parser.add_argument(
        "--exclude-regex",
        default=None,
        help="Exclude matching parameter names after applying all other filters",
    )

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

    parser.add_argument("--deterministic", dest="is_deterministic", action="store_true")
    parser.add_argument("--seed", type=int, default=0)

    # if set, we modify k% of the selected weights that have the highest score values
    parser.add_argument("--dense-fraction-per-iter", type=float, default=0.0)
    parser.add_argument(
        "--dense-relative-to-whole-model",
        action="store_true",
        help="compute dense removal counts relative to the whole target model",
    )

    parser.add_argument(
        "--out-dir", type=Path, default=Path("results") / EXPERIMENT_FAMILY
    )

    parser.add_argument("--out-file", type=Path, default=None)

    parser.add_argument("--save-mask-artifact", action="store_true")

    parser.add_argument("--print-filename-only", action="store_true")

    # Discover the selected modality without triggering required-argument or
    # --help handling on the full parser, then register modality-specific options.
    mode_parser = argparse.ArgumentParser(add_help=False)
    mode_parser.add_argument(
        "--mode", choices=sorted(MODEL_ADAPTER_DICT), default="llm"
    )
    mode_args, _ = mode_parser.parse_known_args()
    ADD_ARGS_DICT[mode_args.mode](parser)
    args = parser.parse_args()

    # if we set dense mode, unset default sparse mode
    if args.dense_fraction_per_iter > 0:
        args.sparse_k_per_iter = 0

    full_config = util.config_to_dict(args)
    experiment_config = FragileWeightsConfig.from_config(full_config)
    if args.datasets_config is not None:
        datasets = util.load_json(args.datasets_config)
        if not isinstance(datasets, dict):
            raise TypeError("--datasets-config must contain a JSON object")
        full_config["datasets"] = datasets
    result_config = make_result_config(materialize_dataset_config(full_config))

    res_fname = args.out_file
    if res_fname is None:
        res_fname = make_default_res_fname(result_config)

    res_path = args.out_dir / res_fname
    if args.print_filename_only:
        print(res_path)
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)

    log.info("creating model")
    adapter = MODEL_ADAPTER_DICT[args.mode].from_config(result_config)

    run_simple_fragile_weights(
        adapter,
        experiment_config,
        result_path=res_path,
        additional_meta=result_config,
    )


if __name__ == "__main__":
    main()
