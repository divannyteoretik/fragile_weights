import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from transformers import AutoTokenizer

from fragile_weights.act_based.core import InferenceInfo, WeightInfo
from fragile_weights.act_based.input_tokens_type import (
    InputTokensType,
    get_calib_input_tokens,
)
from fragile_weights.act_based.model_wrapper import ModelWrapper
from fragile_weights.common import util
from fragile_weights.common.llm_util import eval_ppl_and_acc
from fragile_weights.common.util import log
from fragile_weights.config.dataset_configs import (
    LLM_EVAL_ACC_TASKS,
    LLM_EVAL_PPL_TASKS,
)
from fragile_weights.config.global_config import SAVE_LA_INPUTS_AND_WEIGHTS


# TODO?: re-use the compute_la_dynamics function
def compute_random_dynamics(
    model_wrapper: ModelWrapper,
    model_inputs,
    inference_infos: list[InferenceInfo] | list[dict],
    transform_weights_fn=None,
    eval_fn=None,
    randomize_first_dim=True,
    randomize_second_dim=True,
    seed=0,
):
    if not callable(transform_weights_fn):
        raise ValueError("transform_weights_fn must be callable")
    if not inference_infos:
        raise ValueError("inference_infos must contain a baseline result")
    # Work on independent dictionaries for both live and loaded experiment records.
    inference_infos = util.convert_to_serializable(inference_infos)
    cumulative_time_taken = 0
    start_time = time.time()

    # the first result without removed weights is the same as the original one
    random_inference_infos = [inference_infos[0]]

    torch.manual_seed(seed)
    np.random.seed(seed)
    # we generate random indices in batches since generating them one by one
    # takes too much time when we remove thousands of weights
    for iteration, iinfo in enumerate(inference_infos[1:]):
        log.info(f"========== Iteration {iteration} ==========")

        la_layer_names = [
            la["layer_name"] for la in iinfo["activation_info"]["large_activations"]
        ]
        wb_shapes = {}
        for la in iinfo["activation_info"]["large_activations"]:
            layer = model_wrapper.get_layer_by_name(la["layer_name"])
            wb_shapes[la["layer_name"]] = {
                "weight": layer.weight.shape,
                "bias": layer.bias.shape
                if hasattr(layer, "bias") and layer.bias is not None
                else None,
            }

        n_wb_removed_dict = {
            l_name: {"weight": 0, "bias": 0} for l_name in la_layer_names
        }
        for wi in iinfo["weights_removed"]:
            n_wb_removed_dict[wi["layer_name"]][wi["type"]] += 1

        _n_total_weights_removed = len(iinfo["weights_removed"])

        wb_random_idxs: dict[str, dict[str, NDArray[np.int64]]] = {
            l_name: {} for l_name in la_layer_names
        }
        for l_name in la_layer_names:
            n_wb_removed = n_wb_removed_dict[l_name]
            if n_wb_removed["weight"] > 0:
                weight_shape = wb_shapes[l_name]["weight"]
                if weight_shape is None:
                    raise ValueError(f"{l_name}: cannot randomize absent weights")
                w1_max_idx = weight_shape[0]
                w1_idxs = np.random.randint(0, w1_max_idx, (n_wb_removed["weight"],))
                if len(weight_shape) > 1:
                    w2_max_idx = weight_shape[1]
                    w2_idxs = np.random.randint(
                        0, w2_max_idx, (n_wb_removed["weight"],)
                    )
                    wb_random_idxs[l_name]["weight"] = np.stack(
                        (w1_idxs, w2_idxs), axis=1
                    )
                else:
                    wb_random_idxs[l_name]["weight"] = w1_idxs
            if n_wb_removed["bias"] > 0:
                bias_shape = wb_shapes[l_name]["bias"]
                if bias_shape is None or len(bias_shape) != 1:
                    raise ValueError(f"{l_name}: expected a one-dimensional bias")
                wb_random_idxs[l_name]["bias"] = np.random.randint(
                    0, bias_shape[0], (n_wb_removed["bias"],)
                )

        cur_rand_idx_dict = {
            l_name: {"weight": 0, "bias": 0} for l_name in la_layer_names
        }
        for i, wi in enumerate(iinfo["weights_removed"]):
            layer = model_wrapper.get_layer_by_name(wi["layer_name"])
            new_wi = copy.deepcopy(wi)

            idx = util.convert_to_serializable(wi["idx"])
            if hasattr(idx, "__len__"):
                if len(wi["idx"]) == 2:
                    cur_idx_idx = cur_rand_idx_dict[wi["layer_name"]]["weight"]
                    rand_idx1, rand_idx2 = wi["idx"]
                    if randomize_first_dim:
                        rand_idx1 = wb_random_idxs[wi["layer_name"]][wi["type"]][
                            cur_idx_idx
                        ][0]
                    if randomize_second_dim:
                        rand_idx2 = wb_random_idxs[wi["layer_name"]][wi["type"]][
                            cur_idx_idx
                        ][1]
                    new_wi["idx"] = (rand_idx1, rand_idx2)
                    new_wi["weight_value"] = getattr(layer, wi["type"])[new_wi["idx"]]
                    cur_rand_idx_dict[wi["layer_name"]][wi["type"]] += 1
                elif len(wi["idx"]) == 1:
                    rand_idx1 = wi["idx"][0]
                    cur_idx_idx = cur_rand_idx_dict[wi["layer_name"]][wi["type"]]
                    if randomize_first_dim or randomize_second_dim:
                        rand_idx1 = wb_random_idxs[wi["layer_name"]][wi["type"]][
                            cur_idx_idx
                        ]
                    new_wi["idx"] = rand_idx1

                    cur_rand_idx_dict[wi["layer_name"]][wi["type"]] += 1
                    new_wi["weight_value"] = getattr(layer, wi["type"])[rand_idx1]
            else:
                if randomize_first_dim or randomize_second_dim:
                    cur_idx_idx = cur_rand_idx_dict[wi["layer_name"]][wi["type"]]
                    rand_idx1 = wb_random_idxs[wi["layer_name"]][wi["type"]][
                        cur_idx_idx
                    ]
                    new_wi["idx"] = rand_idx1
                    log.info(
                        f"layer name: {wi['layer_name']}, type: {wi['type']}, "
                        f"shape: {getattr(layer, wi['type']).shape}, {rand_idx1=}"
                    )
                    new_wi["weight_value"] = getattr(layer, wi["type"])[rand_idx1]
                    cur_rand_idx_dict[wi["layer_name"]][wi["type"]] += 1

            new_idx = new_wi["idx"]
            if isinstance(new_idx, (list, tuple)):
                new_idx = tuple(int(i) for i in new_idx)
                if len(new_idx) == 1:
                    new_idx = new_idx[0]
            else:
                new_idx = int(new_idx)
            new_wi["idx"] = new_idx
            new_wi["activation_idx"] = tuple(new_wi["activation_idx"])
            new_wi["weight_value"] = getattr(layer, wi["type"])[new_idx].detach().cpu()
            iinfo["weights_removed"][i] = new_wi

        log.info(f"len(iinfo['weights_removed']): {len(iinfo['weights_removed'])}")
        w_removed_arr = [WeightInfo(**winfo) for winfo in iinfo["weights_removed"]]
        transform_weights_fn(model_wrapper, w_removed_arr)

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
    randomize_first_dim=True,
    randomize_second_dim=False,
    use_eval_tasks_from_global_config=True,
    transform_weights_fn=None,
    seed=0,
    skip_repeated_experiments=True,
):
    experiment_data = util.load_lz4_msgpack_obj(fpath)
    experiment_data = util.convert_to_serializable(experiment_data)
    inference_infos = experiment_data["inference_infos"]
    experiment_info = experiment_data["info"]
    first_iinfo = inference_infos[0]

    experiment_info["experiment_params"]["rand_d1"] = randomize_first_dim
    experiment_info["experiment_params"]["rand_d2"] = randomize_second_dim
    experiment_info["experiment_params"]["seed"] = seed

    experiment_info["experiment_params_names"]["rand_d1"] = randomize_first_dim
    experiment_info["experiment_params_names"]["rand_d2"] = randomize_second_dim
    experiment_info["experiment_params_names"]["seed"] = seed

    fname_base = util.get_short_fname_from_named_params(
        experiment_info["experiment_params_names"]
    )

    res_dir = fpath.parent
    result_fpath = res_dir / f"{fname_base}.msgpack.lz4"
    if result_fpath.exists() and skip_repeated_experiments:
        log.info(f"skipping experiment: {result_fpath} already exists")
        return result_fpath

    log.info(f"experiment_data: {experiment_data.keys()}")
    checkpoint = experiment_info["experiment_params"]["model"]
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model_inputs_type_val = experiment_info["experiment_params"]["input_tokens_type"]
    if isinstance(model_inputs_type_val, int):
        model_inputs = InputTokensType(model_inputs_type_val)
    elif isinstance(model_inputs_type_val, InputTokensType):
        model_inputs = model_inputs_type_val
    else:
        raise TypeError(f"Unsupported model_inputs_type_val: {model_inputs_type_val}")

    input_tokens = get_calib_input_tokens(tokenizer, model_inputs)
    model_wrapper = ModelWrapper(checkpoint, device_map="sequential")
    model = model_wrapper._model_original
    device = next(model.parameters()).device
    input_tokens_tensor = torch.tensor([input_tokens], device=device)
    model_inputs = {"input_ids": input_tokens_tensor}
    n_samples = experiment_info["experiment_params"]["n_samples"]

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
        randomize_first_dim=randomize_first_dim,
        randomize_second_dim=randomize_second_dim,
        transform_weights_fn=transform_weights_fn,
    )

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
    parser.add_argument(
        "--force", action="store_true", help="recompute existing randomized runs"
    )
    args = parser.parse_args()
    transform_weights_fn = ModelWrapper.remove_weights
    experiment_fname_arr = args.experiment_fpaths
    for experiment_fname in experiment_fname_arr:
        for seed in args.seeds:
            get_rand_maxactivation_dynamics(
                experiment_fname,
                transform_weights_fn=transform_weights_fn,
                seed=seed,
                skip_repeated_experiments=not args.force,
            )
