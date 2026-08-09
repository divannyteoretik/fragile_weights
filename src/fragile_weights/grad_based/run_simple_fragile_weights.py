"""Minimal fragile-weight search: gradients, sparse top-k zeroing, evaluation.

There is deliberately no activation capture, layer discovery, module monkey
patching, gradient serialization, or dense mask artifact. Gradients remain in
``parameter.grad`` only until the current iteration's sparse top-k is selected.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from fragile_weights import RESULTS_DIR
from fragile_weights.common import util
from fragile_weights.common.eval_util import (
    build_llm_inputs,
    eval_ppl_and_acc,
    llm_loss,
)
from fragile_weights.common.util import log
from fragile_weights.config.dataset_configs import (
    CALIB_CODEPARROT_PARAMS,
    LLM_EVAL_ACC_TASKS,
    LLM_EVAL_PPL_TASKS,
)
from fragile_weights.grad_based import EXPERIMENT_FAMILY
from fragile_weights.grad_based.act_helpers import ActivationTopKCollector
from fragile_weights.grad_based.grad_helpers import (
    apply_sparse_removals,
    collect_loss_gradients,
    make_dense_global_topk_mask_generator,
    select_sparse_global_topk,
)
from fragile_weights.grad_based.grad_score_fn import GRAD_SCORE_FN
from fragile_weights.grad_based.parameter_filters import (
    FILTERS,
    PhysicalRole,
    ParamFilter,
)


def _write_json(path: Path, value: Any) -> None:
    with open(path, "w") as f:
        json.dump(value, f, indent=2, sort_keys=True, default=str)


@dataclass
class SparseRemoval:
    selected_weights: list[int]


# Sparse removals
# just keep a list of weight infos
# weightinfo: param_name, idx, score, value

# Dense removals
# full results logging - saving mask artifacts to the disk. Need MaskArtifact
# brief results logging - saving only {param_name: removed_count}, simple dict
# we also need {param_name: removed_fraction} or {param_name: numel} to compute
# fraction of removed weights per parameter
# can we have this in MaskArtifact?

# in both cases, we can keep track of the number of removed weights per parameter
# Options:
# 1. {param_name: {'removed': int, 'numel': int}}
# 2. param_numel: {'parameter_name': int}, param_removed: {'parameter_name': int}


class RmParamStats:
    numel: int
    n_removed: int = 0
    rm_fraction: float = field(init=False)

    def _post_init_(self) -> None:
        self.rm_fraction = self.n_removed / self.numel


class ModelRmParamStats:
    stats_dict: dict[str, RmParamStats] = field(default_factory=dict)


class RmParamStats:
    stats_list: list[ModelRmParamStats] = field(default_factory=list)

    def get_total_stats(self) -> ModelRmParamStats:
        total_stats = ModelRmParamStats()
        for param_name, stat in self.stats_list[0].stats_dict.items():
            total_stats.stats_dict[param_name] = RmParamStats(numel=stat.numel)
        for stats in self.stats_list:
            for param_name, stat in stats.stats_dict.items():
                total_stats.stats_dict[param_name].n_removed += stat.n_removed
        return total_stats


@dataclass
class FragileWeightsIterationResult:
    iteration: int
    act_collector: ActivationTopKCollector | None
    rm_stats: ModelRmParamStats

    def get_rm_stats_history(self) -> RepepatedRmParamStats:
        rm_stats_history = RepepatedRmParamStats()
        for result in self.history:
            rm_stats_history.stats_list.append(result.rm_stats)
        return rm_stats_history


@dataclass
class FragileWeightsLaunchResult:
    config: dict[str, Any]
    history: list[dict[str, Any]]

    def write_json(self, path: Path) -> None:
        res_dict = asdict(self)
        _write_json(path, res_dict)


def dict_hash(a_dict: dict[str, Any], hash_len: int = 16) -> str:
    a_dict = util.convert_to_serializable(a_dict)
    dict_str = json.dumps(a_dict, sort_keys=True)
    dict_hash = hashlib.sha256(dict_str.encode()).hexdigest()
    return dict_hash[:hash_len]


def make_default_res_fname(config: dict[str, Any]) -> str:
    res_name = config["model"].split("/")[-1]

    if config["dense_mask_fraction"] > 0:
        rm_fraction = config["dense_mask_fraction"]
        res_name += f"__dense_{rm_fraction:.04f}"
    else:
        rm_per_iter = config["k_per_iter"]
        res_name += f"__sparse_{rm_per_iter:04d}"

    filter_name = config["filter"]
    res_name += f"__filter_{filter_name}"

    n_iters = config["iterations"]
    res_name += f"__n_iters_{n_iters:04d}"

    config_no_seed = config.copy()
    del config_no_seed["seed"]
    res_name += f"__config_{dict_hash(config_no_seed)}"
    res_name += f"__seed_{config['seed']}"
    return res_name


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
    parser.add_argument("--act-bs", type=int, default=10)
    parser.add_argument("--act-topk-k", type=int, default=10)

    parser.add_argument("--calib-samples", type=int, default=8)
    parser.add_argument("--calib-max-length", type=int, default=256)
    parser.add_argument("--calib-bs", type=int, default=1)

    # if set, all gradients are collected on the model, not just the selected parameters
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
    parser.add_argument("--k-per-iter", type=int, default=1)
    parser.add_argument(
        "--score", choices=sorted(GRAD_SCORE_FN), default="neg_grad_x_w"
    )
    parser.add_argument("--score-chunk-size", type=int, default=4_000_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--accuracy-tasks", nargs="*", default=LLM_EVAL_ACC_TASKS)

    # if set, we modify k% of the selected weights that have the highest score values
    parser.add_argument("--dense-mask-fraction", type=float, default=0.0)
    parser.add_argument("--dense-relative-to-whole-model", action="store_true")

    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR / EXPERIMENT_FAMILY)
    parser.add_argument("--out-file", type=Path, default=None)

    args = parser.parse_args()

    res_fname = args.out_file
    config = vars(args)
    if res_fname is None:
        res_fname = make_default_res_fname(config)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    res_fname = args.out_dir / res_fname

    log.info("=" * 100)
    log.info(f"results file name: {res_fname}")
    log.info("=" * 100)
    torch.manual_seed(args.seed)

    log.info("creating model and tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=util.torch_dtype(args.dtype),
        device_map=args.device_map,
        use_cache=args.use_cache,
    )
    if not args.use_cache:
        log.info("disabling use_cache")
        model.config.use_cache = False

    model.eval()
    # embedding = model.get_input_embeddings()
    # device = embedding.weight.device if embedding is not None else next(model.parameters()).device

    filter = FILTERS.get(args.filter, None)
    if args.filter == "custom":
        roles = [
            PhysicalRole(role.strip())
            for role in args.filter_roles.split(",")
            if role.strip()
        ]
        filter = ParamFilter(
            name="custom",
            param_regex=args.filter_regex,
            roles=roles,
            inverse=args.filter_inverse,
        )

    names = list(filter.resolve(model))

    parameter_names = tuple(names)
    if not parameter_names:
        raise ValueError("parameter scope is empty")

    n_kept_elements = sum(
        dict(model.named_parameters())[name].numel() for name in parameter_names
    )
    n_total_elements = sum(p.numel() for p in model.parameters())
    log.info(
        "scope: tensors=%d elements=%d total_elements=%d fraction=%.2f",
        len(parameter_names),
        n_kept_elements,
        n_total_elements,
        n_kept_elements / n_total_elements,
    )

    def evaluate():
        return eval_ppl_and_acc(
            model,
            tokenizer,
            args.eval_samples,
            args.accuracy_tasks,
            LLM_EVAL_PPL_TASKS,
            args.eval_bs,
        )

    calib_ds_params = CALIB_CODEPARROT_PARAMS
    ppl_calib_params = {
        "max_length": args.calib_max_length,
        "n_samples": args.calib_samples,
    }
    calib_ds_params = replace(calib_ds_params, **ppl_calib_params)

    calib_inputs = build_llm_inputs(tokenizer, calib_ds_params)

    device = next(model.parameters()).device
    if args.act_samples > 0:
        act_params = {
            "max_length": args.act_max_length,
            "n_samples": args.act_samples,
        }
        act_ds_params = replace(calib_ds_params, **act_params)
        act_inputs = build_llm_inputs(tokenizer, act_ds_params)

    def collect_act():
        act_collector = ActivationTopKCollector(topk_k_to_collect=args.act_topk_k)
        act_collector.set_hooks(model)
        log.info("collecting large activations")
        data = act_inputs.get_data(device)
        with torch.inference_mode():
            model(**data)
        act_collector.finalize()
        # log.info(f"per layer top-k activations: {act_collector.topk_per_module}")
        log.info(f"global top-k activations: {act_collector.global_topk_values}")

        return act_collector

    history: list[dict[str, Any]] = [
        {
            "iteration": 0,
            "gradient_source_iteration": None,
            "removed_total": 0,
            "selected_by_parameter": {},
            "evaluation": evaluate(),
        }
    ]
    if args.act_samples > 0:
        history[0]["act_collector"] = collect_act()

    _write_json(Path(res_fname).with_suffix(".json"), history)
    log.info("simple iteration=0 evaluation=%s", history[0]["evaluation"])
    already_removed: dict[str, set[int]] = {}

    removed_total = 0
    rm_count_per_parameter: dict[str, int] = {name: 0 for name in parameter_names}
    rm_fraction_per_parameter: dict[str, float] = {
        name: 0.0 for name in parameter_names
    }

    for iteration in range(1, args.iterations + 1):
        calibration_metric = collect_loss_gradients(
            model,
            grad_fn=llm_loss,
            nn_inputs=calib_inputs,
            parameter_names=parameter_names,
            micro_bs=args.calib_bs,
            all_grads_on_collection=args.all_grads_on_collection,
        )

        if args.dense_mask_fraction > 0:
            k_dense = round(args.dense_mask_fraction * n_kept_elements)
            if args.dense_relative_to_whole_model:
                k_dense = round(args.dense_mask_fraction * n_total_elements)
            mask_iterator = make_dense_global_topk_mask_generator(
                model,
                parameter_names=parameter_names,
                score_fn=GRAD_SCORE_FN[args.score],
                k=k_dense,
                select="remove",
                chunk_size=args.score_chunk_size,
                excluded=already_removed,
            )

            removed_this_iter = 0
            for mask in mask_iterator:
                counts = mask.apply(model)
                rm_count_per_parameter[mask.parameter_name] = counts
                n_params = mask.numel
                rm_fraction_per_parameter[mask.parameter_name] = counts / n_params
                removed_total += counts
                removed_this_iter += counts

            selected = []
        else:
            selected = select_sparse_global_topk(
                model,
                parameter_names,
                GRAD_SCORE_FN[args.score],
                k=args.k_per_iter,
                already_removed=already_removed,
                chunk_size=args.score_chunk_size,
            )
            removed_this_iter = apply_sparse_removals(model, selected, already_removed)
            removed_total = sum(len(indices) for indices in already_removed.values())

        model.zero_grad(set_to_none=True)

        act_collector = None
        if args.act_samples > 0:
            act_collector = collect_act()

        result = {
            "iteration": iteration,
            "removed_this_iteration": removed_this_iter,
            "removed_total": removed_total,
            # "selected_by_parameter": ,
            "selected_weights": selected,
            "calibration_metric": calibration_metric,
            "evaluation": evaluate(),
        }

        if args.act_samples > 0:
            result["act_collector"] = act_collector

        rm_count_per_parameter_sorted = sorted(
            rm_count_per_parameter.items(), key=lambda x: x[1], reverse=True
        )
        rm_fraction_per_parameter_sorted = sorted(
            rm_fraction_per_parameter.items(), key=lambda x: x[1], reverse=True
        )

        if args.dense_mask_fraction > 0:
            result["rm_fraction_per_parameter"] = dict(rm_fraction_per_parameter_sorted)
            # result["rm_count_per_parameter"] = dict(rm_count_per_parameter_sorted)
        history.append(result)
        # _write_json(Path(res_fname).with_suffix(".json"), history)
        launch_result = FragileWeightsLaunchResult(config=config, history=history)
        launch_result.write_json(Path(res_fname).with_suffix(".json"))
        result_filtered = {k: v for k, v in result.items()}

        if args.act_samples > 0:
            del result_filtered["act_collector"]
            result_filtered["act_collector"] = {
                "global_topk_values": [
                    a.value for a in act_collector.global_topk_values
                ],
            }
        # del result_filtered["count_per_parameter"]
        # result_filtered["count_per_parameter_top10"] = dict(count_per_parameter_top10)

        log.info("simple result=%s", result_filtered)


if __name__ == "__main__":
    main()
