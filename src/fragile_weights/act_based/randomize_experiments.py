import argparse
import copy
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from fragile_weights.act_based.core import InferenceInfo, WeightInfo
from fragile_weights.act_based.model_wrapper import ModelWrapper
from fragile_weights.common import util
from fragile_weights.common.llm_util import eval_ppl_and_acc
from fragile_weights.common.util import log
from fragile_weights.config.dataset_configs import (
    LLM_EVAL_ACC_TASKS,
    LLM_EVAL_PPL_TASKS,
)
from fragile_weights.config.global_config import SAVE_LA_INPUTS_AND_WEIGHTS


# it will be very slow on thousands of weights, but it's simple
def compute_random_dynamics(
    model_wrapper: ModelWrapper,
    model_inputs,
    inference_infos: list[InferenceInfo] | list[dict],
    transform_weights_fn=None,
    eval_fn=None,
    seed=0,
    randomize_x_factor=1,
    re_eval_zeroth=False,
):
    if not callable(transform_weights_fn):
        raise ValueError("transform_weights_fn must be callable")
    if randomize_x_factor < 1:
        raise ValueError("randomize_x_factor must be at least 1")
    if not inference_infos:
        raise ValueError("inference_infos must contain a baseline result")
    # Work on independent dictionaries for both live and loaded experiment records.
    inference_infos = util.convert_to_serializable(inference_infos)
    cumulative_time_taken = 0
    start_time = time.time()

    # the first result without removed weights is the same as the original one
    random_inference_infos = [inference_infos[0]]
    if re_eval_zeroth and eval_fn is None:
        raise ValueError("eval_fn is required when re_eval_zeroth=True")
    if re_eval_zeroth and eval_fn is not None:
        eval_results = eval_fn(model_wrapper._model_original)
        baseline = random_inference_infos[0]
        if isinstance(baseline, InferenceInfo):
            baseline.eval_results = eval_results
        else:
            baseline["eval_results"] = eval_results

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    used_random_idxs: dict[tuple[str, str], set[int]] = {}
    available_counts: dict[tuple[str, str], int] = {}
    for iteration, iinfo in enumerate(inference_infos[1:]):
        log.info(f"========== Iteration {iteration} ==========")
        randomized_weights = []

        for source_wi in iinfo["weights_removed"]:
            layer = model_wrapper.get_layer_by_name(source_wi["layer_name"])
            parameter = getattr(layer, source_wi["type"])
            key = (source_wi["layer_name"], source_wi["type"])
            used = used_random_idxs.setdefault(key, set())
            available_counts.setdefault(key, int(torch.count_nonzero(parameter).item()))

            for _ in range(randomize_x_factor):
                if available_counts[key] == 0:
                    raise ValueError(f"no weights left to remove from {key}")

                while True:
                    flat_idx = int(rng.integers(parameter.numel()))
                    if flat_idx not in used and parameter.reshape(-1)[flat_idx] != 0:
                        break

                used.add(flat_idx)
                available_counts[key] -= 1
                idx_tuple = tuple(
                    int(i) for i in np.unravel_index(flat_idx, parameter.shape)
                )
                idx = idx_tuple[0] if parameter.ndim == 1 else idx_tuple

                new_wi = copy.deepcopy(source_wi)
                new_wi["idx"] = idx
                new_wi["activation_idx"] = tuple(new_wi["activation_idx"])
                new_wi["weight_value"] = parameter[idx].detach().cpu()
                randomized_weights.append(new_wi)
                transform_weights_fn(model_wrapper, [WeightInfo(**new_wi)])

        iinfo["weights_removed"] = randomized_weights
        log.info(f"len(iinfo['weights_removed']): {len(randomized_weights)}")

        eval_results = {}
        if eval_fn is not None:
            eval_results = eval_fn(model_wrapper._model_original)

        cumulative_time_taken += time.time() - start_time
        random_inference_infos.append(
            InferenceInfo(
                iteration=iinfo["iteration"],
                input_tokens=iinfo["input_tokens"],
                eval_results=eval_results,
                cumulative_time_taken=cumulative_time_taken,
                weights_removed=iinfo["weights_removed"],
                activation_info=iinfo["activation_info"],
            )
        )
    return random_inference_infos


def get_rand_maxactivation_dynamics(
    fpath: Path,
    use_eval_tasks_from_global_config=True,
    transform_weights_fn=None,
    seed=0,
    skip_repeated_experiments=True,
    randomize_x_factor=1,
    device_map=None,
    dtype=None,
):
    if randomize_x_factor < 1:
        raise ValueError("randomize_x_factor must be at least 1")

    experiment_data = util.load_lz4_msgpack_obj(fpath)
    experiment_data = util.convert_to_serializable(experiment_data)
    inference_infos = experiment_data["inference_infos"]
    experiment_info = experiment_data["info"]
    first_iinfo = inference_infos[0]

    eparams = experiment_info["experiment_params"]
    eparams_names = experiment_info["experiment_params_names"]

    re_eval_zeroth = False

    if device_map is None:
        device_map = eparams["device_map"]
    if dtype is None:
        dtype = eparams["dtype"]

    dmap_orig = eparams["device_map"]
    if device_map is not None and dmap_orig != device_map:
        log.warning("=" * 100)
        log.warning(
            f"the original experiment was perormed on {dmap_orig}, "
            f"randomizing on {device_map}; results may be incomparable"
        )
        log.warning("=" * 100)
        re_eval_zeroth = True

    dtype_orig = eparams["dtype"]
    if dtype is not None and dtype_orig != dtype:
        log.warning("=" * 100)
        log.warning(
            f"the original experiment was perormed on {dtype_orig}, "
            f"randomizing on {dtype}; results may be incomparable"
        )
        log.warning("=" * 100)
        re_eval_zeroth = True

    eparams["seed"] = seed
    eparams["randomize_x_factor"] = randomize_x_factor
    eparams["device_map"] = device_map
    eparams["dtype"] = dtype

    eparams_names["seed"] = seed
    eparams_names["randomize_x_factor"] = randomize_x_factor
    eparams_names["device_map"] = device_map
    eparams_names["dtype"] = dtype

    fname_base = util.get_short_fname_from_named_params(eparams_names)

    res_dir = fpath.parent
    result_fpath = res_dir / f"{fname_base}.msgpack.lz4"
    if result_fpath.exists() and skip_repeated_experiments:
        log.info(f"skipping experiment: {result_fpath} already exists")
        return result_fpath

    log.info(f"experiment_data: {experiment_data.keys()}")
    checkpoint = experiment_info["experiment_params"]["model"]
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model_wrapper = ModelWrapper(checkpoint, device_map=device_map, dtype=dtype)
    model = model_wrapper._model_original
    device = next(model.parameters()).device

    saved_input_tokens = first_iinfo["input_tokens"]
    if not saved_input_tokens:
        raise ValueError("saved experiment has no calibration input tokens")
    if isinstance(saved_input_tokens[0], int):
        saved_input_tokens = [saved_input_tokens]
    input_ids = torch.tensor(saved_input_tokens, device=device)
    model_inputs = {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
    }
    n_samples = eparams["n_samples"]

    def eval_fn(some_model):
        if use_eval_tasks_from_global_config:
            acc_tasks = LLM_EVAL_ACC_TASKS
            ppl_tasks = LLM_EVAL_PPL_TASKS
        else:
            saved_eval = first_iinfo["eval_results"] or {}
            acc_tasks = list(saved_eval.get("acc", {}).get("results", {}))
            saved_ppl_paths = set(saved_eval.get("ppl", {}))
            known_tasks = {task.path: task for task in LLM_EVAL_PPL_TASKS}
            missing = saved_ppl_paths - known_tasks.keys()
            if missing:
                raise ValueError(
                    f"No dataloader configuration for PPL tasks: {missing}"
                )
            ppl_tasks = [known_tasks[path] for path in sorted(saved_ppl_paths)]

        eval_batch_size = int(eparams.get("eval_batch_size", 1))
        eval_max_length = int(
            eparams.get("eval_max_length", LLM_EVAL_PPL_TASKS[0].max_length)
        )
        ppl_tasks = [
            replace(
                task,
                batch_size=eval_batch_size,
                max_length=eval_max_length,
            )
            for task in ppl_tasks
        ]
        log.info(f"acc_tasks: {acc_tasks}")
        log.info(f"ppl_tasks: {ppl_tasks}")
        return eval_ppl_and_acc(
            some_model,
            tokenizer=tokenizer,
            n_samples=n_samples,
            acc_tasks=acc_tasks,
            ppl_tasks=ppl_tasks,
        )

    rand_iinfos = compute_random_dynamics(
        model_wrapper,
        model_inputs,
        inference_infos,
        eval_fn=eval_fn,
        seed=seed,
        transform_weights_fn=transform_weights_fn,
        randomize_x_factor=randomize_x_factor,
        re_eval_zeroth=re_eval_zeroth,
    )

    del model_wrapper

    if not SAVE_LA_INPUTS_AND_WEIGHTS:
        print("removing weights and inputs")
        for iinfo in rand_iinfos:
            util.remove_la_weights_and_inputs(iinfo)

    experiment_data["inference_infos"] = rand_iinfos
    experiment_data = util.convert_to_serializable(experiment_data)
    res_dir.mkdir(parents=True, exist_ok=True)
    log.info(f"Saving results to {result_fpath}")
    util.save_lz4_msgpack_obj(experiment_data, result_fpath)
    return result_fpath


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment_fpaths", type=Path, nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--randomize-x-factor", "--x-factor", type=int, default=1)
    parser.add_argument(
        "--force", action="store_true", help="recompute existing randomized runs"
    )
    parser.add_argument(
        "--device-map", choices=["cuda", "auto", "cpu", "mps"], default=None
    )
    parser.add_argument(
        "--dtype",
        choices=["float32", "float16", "bfloat16"],
        default=None,
    )
    args = parser.parse_args()
    if args.randomize_x_factor < 1:
        parser.error("--randomize-x-factor must be at least 1")
    transform_weights_fn = ModelWrapper.remove_weights
    experiment_fname_arr = args.experiment_fpaths
    for experiment_fname in experiment_fname_arr:
        for seed in args.seeds:
            get_rand_maxactivation_dynamics(
                experiment_fname,
                transform_weights_fn=transform_weights_fn,
                seed=seed,
                skip_repeated_experiments=not args.force,
                randomize_x_factor=args.randomize_x_factor,
                device_map=args.device_map,
                dtype=args.dtype,
            )
