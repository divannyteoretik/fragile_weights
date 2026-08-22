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
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase

from fragile_weights import RESULTS_DIR
from fragile_weights.common import util
from fragile_weights.common.eval_util import (
    eval_ppl_and_acc,
    get_llm_input_device,
    llm_loss,
    make_llm_padded_dataloader,
)
from fragile_weights.common.util import log
from fragile_weights.config.dataset_configs import (
    ACT_CODEPARROT_PARAMS,
    CALIB_CODEPARROT_PARAMS,
    LLM_EVAL_ACC_TASKS,
    LLM_EVAL_PPL_TASKS,
)
from fragile_weights.grad_based import EXPERIMENT_FAMILY
from fragile_weights.grad_based.act_helpers import (
    ActivationTopKCollector,
    transformer_dim_reduction,
)
from fragile_weights.grad_based.grad_helpers import (
    MaskArtifact,
    ParameterRemovalInfo,
    WeightInfo,
    apply_global_topk_masks,
    apply_sparse_removals,
    collect_loss_gradients,
    get_sparse_param_removal_info,
    make_dense_global_topk_mask_generator,
    select_sparse_global_topk,
)
from fragile_weights.grad_based.grad_score_fn import GRAD_SCORE_FN
from fragile_weights.grad_based.parameter_filters import (
    FILTERS,
    ParamFilter,
    PhysicalRole,
)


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

    res_name += f"__seed_{config['seed']}"
    res_name += ".json"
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
    parser.add_argument("--act-bs", type=int, default=1)
    parser.add_argument("--act-topk-k", type=int, default=10)

    parser.add_argument("--calib-samples", type=int, default=8)
    parser.add_argument("--calib-max-length", type=int, default=256)
    parser.add_argument("--calib-bs", type=int, default=1)

    # if set, all gradients are collected on full model
    # otherwise, we collect grads only on parameters selected by the filter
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

    parser.add_argument("--save-mask-artifact", action="store_true")

    args = parser.parse_args()

    res_fname = args.out_file
    config = vars(args)
    if res_fname is None:
        res_fname = make_default_res_fname(config)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    res_path = args.out_dir / res_fname
    log.info("=" * 100)
    log.info(f"results path: {res_path}")
    log.info("=" * 100)

    torch.manual_seed(args.seed)

    log.info("creating model and tokenizer")
    loaded_tokenizer = AutoTokenizer.from_pretrained(args.model)
    if not isinstance(loaded_tokenizer, PreTrainedTokenizerBase):
        raise TypeError(
            f"unsupported tokenizer type: {type(loaded_tokenizer).__name__}"
        )
    tokenizer: PreTrainedTokenizerBase = loaded_tokenizer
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
    param_filter = FILTERS.get(args.filter)
    if args.filter == "custom":
        roles = [
            PhysicalRole(role.strip())
            for role in args.filter_roles.split(",")
            if role.strip()
        ]
        param_filter = ParamFilter(
            name="custom",
            param_regex=args.filter_regex,
            roles=roles,
            inverse=args.filter_inverse,
        )
    if param_filter is None:
        parser.error(f"unknown parameter filter: {args.filter}")

    names = list(param_filter.resolve(model))

    parameter_names = tuple(names)
    if not parameter_names:
        raise ValueError("parameter scope is empty")

    n_kept_elements = sum(
        dict(model.named_parameters())[name].numel() for name in parameter_names
    )
    n_total_elements = sum(p.numel() for p in model.parameters())
    log.info("=" * 100)
    log.info(
        "scope: tensors=%d elements=%d total_elements=%d fraction=%.2f",
        len(parameter_names),
        n_kept_elements,
        n_total_elements,
        n_kept_elements / n_total_elements,
    )
    log.info("=" * 100)

    def evaluate():
        ppl_tasks = LLM_EVAL_PPL_TASKS
        ppl_tasks = [
            replace(task, n_samples=args.eval_samples, max_length=args.eval_max_length)
            for task in ppl_tasks
        ]

        return eval_ppl_and_acc(
            model,
            tokenizer,
            args.eval_samples,
            args.accuracy_tasks,
            ppl_tasks,
            args.eval_bs,
        )

    input_device = get_llm_input_device(model)

    calib_ds_params = CALIB_CODEPARROT_PARAMS
    calib_params = {
        "max_length": args.calib_max_length,
        "n_samples": args.calib_samples,
    }
    calib_ds_params = replace(calib_ds_params, **calib_params)

    calib_batches = make_llm_padded_dataloader(
        dsp=calib_ds_params,
        tokenizer=tokenizer,
        batch_size=args.calib_bs,
        device=input_device,
    )

    if args.act_samples > 0:
        act_ds_params = ACT_CODEPARROT_PARAMS
        act_params = {
            "max_length": args.act_max_length,
            "n_samples": args.act_samples,
        }
        act_ds_params = replace(act_ds_params, **act_params)
        act_batches = make_llm_padded_dataloader(
            dsp=act_ds_params,
            tokenizer=tokenizer,
            batch_size=args.act_bs,
            device=input_device,
        )

    def collect_act():
        log.info("collecting large activations")
        act_collector = ActivationTopKCollector(
            topk_k_to_collect=args.act_topk_k,
            model=model,
            dim_reduction_fn=transformer_dim_reduction,
        )
        for batch in act_batches:
            act_collector.collect(batch)
        # log.info(f"per layer top-k activations: {act_collector.topk_per_module}")
        log.info("global top-k activations: %s", act_collector.get_topk_global())

        return act_collector

    zeroth_act_collector = None
    if args.act_samples > 0:
        zeroth_act_collector = collect_act()

    zeroth_eval = evaluate()

    launch_result = FragileWeightsLaunchResult(config=config, history=[])

    zeroth_iter = FragileWeightsIterationResult(
        iteration=0,
        sparse_removed_params=None,
        dense_removed_params=None,
        rm_param_stats=None,
        act_collector=zeroth_act_collector,
        eval_result=zeroth_eval,
    )

    launch_result.history.append(zeroth_iter)

    exp_hash = experiment_dict_hash(config)

    already_removed: dict[str, set[int]] = {}
    for iteration in range(1, args.iterations + 1):
        sparse_removed_params = None
        dense_removed_params = None

        collect_loss_gradients(
            model,
            grad_fn=llm_loss,
            batches=calib_batches,
            parameter_names=parameter_names,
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
            )

            save_dir = None
            if args.save_mask_artifact:
                save_dir = args.out_dir / f"{exp_hash}__mask_artifact_{iteration:04d}"

            global_topk_mask_application_result = apply_global_topk_masks(
                model,
                mask_iterator,
                mask_artifact_save_dir=save_dir,
            )
            mask_artifact = global_topk_mask_application_result.mask_artifact
            rm_param_stats = global_topk_mask_application_result.parameter_removal_info
            # Persist only a reference to an artifact that was actually saved.
            dense_removed_params = mask_artifact if save_dir is not None else None

        else:
            sparse_removed_params = select_sparse_global_topk(
                model,
                parameter_names,
                GRAD_SCORE_FN[args.score],
                k=args.k_per_iter,
                already_removed=already_removed,
                chunk_size=args.score_chunk_size,
            )
            apply_sparse_removals(model, sparse_removed_params, already_removed)
            rm_param_stats = get_sparse_param_removal_info(sparse_removed_params)

        model.zero_grad(set_to_none=True)

        act_collector = None
        if args.act_samples > 0:
            act_collector = collect_act()

        nth_eval = None
        if args.eval_samples > 0:
            nth_eval = evaluate()

        nth_iter = FragileWeightsIterationResult(
            iteration=iteration,
            sparse_removed_params=sparse_removed_params,
            dense_removed_params=dense_removed_params,
            rm_param_stats=rm_param_stats,
            act_collector=act_collector,
            eval_result=nth_eval,
        )

        log.info("=" * 100)
        log.info(f"iteration {iteration} results:")
        log.info("simple result=%s", nth_iter.short_summary())
        log.info("=" * 100)
        launch_result.history.append(nth_iter)

        # rewrite on every iteration to have even partial data
        util.write_json(launch_result.model_dump(mode="json"), res_path)


if __name__ == "__main__":
    main()
