import os
import time
from collections.abc import Callable
from dataclasses import replace

import torch
from torch import nn
from transformers import AutoTokenizer, pytorch_utils

from fragile_weights.act_based.core import (
    NORM_CLASSES,
    ActivationInfo,
    InferenceInfo,
    SingleLargeActivationInfo,
    WeightInfo,
)
from fragile_weights.act_based.input_tokens_type import (
    InputTokensType,
    get_calib_model_inputs,
)
from fragile_weights.act_based.la_selection_algorithms import get_topk_activations
from fragile_weights.act_based.layer_selection import SimpleLayerSelection
from fragile_weights.act_based.model_activation_data import ModelActivationData
from fragile_weights.act_based.model_wrapper import ModelWrapper
from fragile_weights.common import util
from fragile_weights.common.llm_util import eval_ppl_and_acc
from fragile_weights.common.util import log
from fragile_weights.config.dataset_configs import (
    CALIB_CODEPARROT_PARAMS,
    LLM_EVAL_ACC_TASKS,
    LLM_EVAL_PPL_TASKS,
)
from fragile_weights.config.global_config import (
    EVAL_ACC,
    SAVE_ACTIVATION_MODE,
    SAVE_LA_INPUTS_AND_WEIGHTS,
    SaveActivationMode,
)


def get_activations_info(
    model_wrapper: ModelWrapper,
    model_inputs,
    get_activations_fn,
    save_activation_mode: SaveActivationMode = SAVE_ACTIVATION_MODE,
    transformer_block_topk_k: int = 10,
    # process_layer_activations_fn,
    # la_layers_selection: LayerSelection,
):
    model_wrapper.model.eval()
    model_wrapper.model.requires_grad_(False)

    # for some reason, the array of such dicts is not working:
    # probably, we somehow modify model weights just by registering hooks
    la_hook_dict_arr = [
        {
            "activations": {},
            "weights": {},
            "inputs": {},
            "biases": {},
            "w_transposed": {},
            "sublayers": {},
        }
        for _ in range(len(model_wrapper.blocks))
    ]

    def get_large_activations_hook(block_idx, name):
        def hook_fn(module, input, output):
            activations = output
            inputs = input[0]

            # log.info(f"{block_idx=}; {name=};  {module.__dict__=}")

            la_hook_dict_arr[block_idx]["activations"][name] = activations
            la_hook_dict_arr[block_idx]["inputs"][name] = inputs
            la_hook_dict_arr[block_idx]["w_transposed"][name] = (
                "conv1d" not in str(type(module)).lower()
            )

            if name in model_wrapper.reverse_layer_map:
                la_hook_dict_arr[block_idx]["sublayers"][name] = (
                    model_wrapper.reverse_layer_map[name]
                )

            if hasattr(module, "weight"):
                # log.info(f"{block_idx}.{name} has weight")
                weights = module.weight
                la_hook_dict_arr[block_idx]["weights"][name] = weights
                log.debug(
                    f"{name} w shape: {weights.shape}; weights dtype: {weights.dtype}"
                )
                biases = None
                if hasattr(module, "bias"):
                    biases = module.bias
                la_hook_dict_arr[block_idx]["biases"][name] = biases

                biases_shape = biases.shape if biases is not None else None
                log.debug(f"{name} {biases_shape=}")

            log.debug(f"{name} inp shape: {inputs.shape}; inputs dtype: {inputs.dtype}")
            log.debug(
                f"{name} out shape: {activations.shape}; out dtype: {activations.dtype}"
            )

        return hook_fn

    hooks = []

    # register hooks
    for block_idx, block in enumerate(model_wrapper.blocks):
        for sublayer_name, sublayer in block.named_modules():
            # I'm not sure if it's possible to also compute large activations
            # inside of the attention mechanism without writing a lot of code,
            # so we work mainly with linear and layernorm layers
            if isinstance(sublayer, (nn.Linear, pytorch_utils.Conv1D, NORM_CLASSES)):
                hooks.append(
                    sublayer.register_forward_hook(
                        get_large_activations_hook(block_idx, sublayer_name)
                    )
                )

    log.info(f"inferencing with inputs: {model_inputs}")

    with torch.no_grad():
        log.info(
            f"model_wrapper.model.device: {model_wrapper.model.device}; "
            f"inputs device: {model_inputs['input_ids'].device}"
        )
        # Activation selection only needs transformer-block outputs. Calling the
        # causal-LM wrapper also computes the vocabulary projection, which is
        # unnecessary here and can trigger Accelerate/SGEMV crashes for
        # single-token float32 CPU inputs on Apple Silicon.
        activation_model = model_wrapper._model_original.base_model
        _ = activation_model(**model_inputs)

    model_activation_data = ModelActivationData(
        model_wrapper,
        la_hook_dict_arr,
    )
    log.debug(f"model_activation_data: {model_activation_data}")

    la_arr = []
    if get_activations_fn:
        la_arr = model_activation_data.get_large_activations(get_activations_fn)
        la_arr = sorted(la_arr, key=lambda x: abs(x.value), reverse=True)

    # if process_layer_activations_fn:
    #     la_arr = process_layer_activations_fn(la_arr)

    log.info(f"large activations (up to 10 vals of {len(la_arr)} LAs): {la_arr[:10]}")

    # Remove hooks
    for h in hooks:
        h.remove()

    model_activation_data.log_activations_maxabs_info()

    activations_data = {}
    absmax_per_channel = None
    if save_activation_mode != SaveActivationMode.NONE:
        activations_data = model_activation_data.get_all_activations_data(
            save_activation_mode=save_activation_mode,
            to_cpu=True,
        )

        # Per-sublayer absmax-over-tokens, used by the gradient-vs-LA cross-check.
        absmax_per_channel = model_activation_data.compute_absmax_per_channel()

    transformer_block_topk = model_activation_data.transformer_block_topk(
        transformer_block_topk_k
    )
    return ActivationInfo(
        large_activations=la_arr,
        activation_layers=activations_data,
        absmax_per_channel=absmax_per_channel,
        transformer_block_topk=transformer_block_topk,
    )


# 1. collect large activations on each layer (e.g., select activations
#    over some threshold, or select topk activations)
# 2. process collected activations (e.g., select topk activations)
# 3. get weights from large activations (e.g., select topk weights)
# 4. transform collected weights (e.g., remove weights)
# 5. evaluate the model (e.g., compute accuracy)
# get_activations_idxs_fn selects activations on each layer
# process_layer_activations_fn processes collected activations
# transform_weights_fn transforms collected weights
# eval_fn evaluates the model
def compute_la_dynamics(
    model_wrapper: ModelWrapper,
    model_inputs,
    get_activations_fn: Callable[
        [ModelActivationData], list[SingleLargeActivationInfo]
    ],
    get_weights_fn: Callable[[list[SingleLargeActivationInfo]], list[WeightInfo]],
    transform_weights_fn=None,
    eval_fn=None,
    n_iterations=100,
    save_activation_mode: SaveActivationMode = SAVE_ACTIVATION_MODE,
    transformer_block_topk_k: int = 10,
    # randomize_activations=False,
    # randomize_weights=False,
):
    log.info("model_inputs: ", model_inputs)

    inference_infos = []
    cumulative_time_taken = 0
    start_time = time.time()

    if eval_fn is not None:
        eval_results = eval_fn(model_wrapper._model_original)

    activation_info = get_activations_info(
        model_wrapper=model_wrapper,
        model_inputs=model_inputs,
        get_activations_fn=get_activations_fn,
        save_activation_mode=save_activation_mode,
        transformer_block_topk_k=transformer_block_topk_k,
    )

    input_tokens_as_list = model_inputs["input_ids"].tolist()

    inference_infos.append(
        InferenceInfo(
            iteration=0,
            input_tokens=input_tokens_as_list,
            eval_results=eval_results,
            cumulative_time_taken=0,
            weights_removed=[],
            activation_info=activation_info,
        )
    )

    n_weights_removed_total = 0
    modified_activations_total = set()
    for i in range(1, n_iterations + 1):
        modified_activations = set()

        log.info(f"==================== Iteration {i} ======================")
        activation_info = get_activations_info(
            model_wrapper=model_wrapper,
            model_inputs=model_inputs,
            get_activations_fn=get_activations_fn,
            save_activation_mode=save_activation_mode,
            transformer_block_topk_k=transformer_block_topk_k,
        )

        # TODO: we might want to randomize activations and perform the rest of the
        # algorithm as usual
        # if randomize_activations:
        #     for la in activation_info.large_activations:
        #         rand_idx = torch.randint(0, la.full_weight_shape[-1], (1,))
        #         la.idx[-1] = rand_idx

        # WARNING: we assume that the first large activation is the max activation
        log.info(
            f"largest activation on specified layers: "
            f"{activation_info.large_activations[0]}"
        )
        new_weights_to_remove = get_weights_fn(activation_info.large_activations)
        n_weights_removed_total += len(new_weights_to_remove)

        if transform_weights_fn is None:
            log.warning("transform_weights_fn is None, using default remove_weights")
            transform_weights_fn = model_wrapper.remove_weights

        transform_weights_fn(new_weights_to_remove)

        eval_results = {}
        if eval_fn is not None:
            eval_results = eval_fn(model_wrapper._model_original)

        # we count activations given that
        # 1. they can be repeated
        # 2. we can skip some activations from activation_info.large_activations
        #    during weights selection
        for wi in new_weights_to_remove:
            activation_descr = (wi.layer_name, wi.activation_idx)
            modified_activations.add(activation_descr)
            modified_activations_total.add(activation_descr)

        log.info("================================================")
        log.info(f"n_weights_removed_total: {n_weights_removed_total}")
        cumulative_time_taken = time.time() - start_time
        log.info(f"n_modified_activations: {len(modified_activations)}")
        log.info(f"n_modified_activations_total: {len(modified_activations_total)}")

        inference_infos.append(
            InferenceInfo(
                iteration=i,
                input_tokens=input_tokens_as_list,
                eval_results=eval_results,
                cumulative_time_taken=cumulative_time_taken,
                weights_removed=new_weights_to_remove,
                activation_info=activation_info,
                modified_activations=modified_activations,
            )
        )
    log.info("computed inference_infos")
    return inference_infos


def compute_and_save_la_dynamics(
    experiment_info: dict,
    results_dir: str | os.PathLike[str] = "results",
    skip_repeated_experiments: bool = True,
):
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)

    log.info(f"Processing {experiment_info}")
    named_params = experiment_info["experiment_params_names"]
    fname_base = util.get_short_fname_from_named_params(named_params)

    log.info(f"fname_base: {fname_base}")
    experiment_params = experiment_info["experiment_params"]

    checkpoint = experiment_params["model"]
    la_layer_type = experiment_params["la_layer_type"]

    # TODO: change block_selection to layer_selection
    # now block_selection is for backwards compatibility
    layer_selection = experiment_params["block_selection"]
    input_tokens_type = experiment_params["input_tokens_type"]

    n_iterations = experiment_params["n_iterations"]

    log.info(f"n_iterations: {n_iterations}")
    result_fname = f"{results_dir}/{fname_base}.msgpack.lz4"

    if os.path.exists(result_fname) and skip_repeated_experiments:
        log.info(f"reusing experiment: {result_fname} already exists")
        return result_fname

    process_maxtoken_only = experiment_params["get_activations_fn_params"].get(
        "maxtoken_only", False
    )

    single_token = input_tokens_type == InputTokensType.BOS_OR_0

    eval_batch_size = int(experiment_params.get("eval_batch_size", 1))
    eval_max_length = int(
        experiment_params.get("eval_max_length", LLM_EVAL_PPL_TASKS[0].max_length)
    )

    if single_token and not process_maxtoken_only and skip_repeated_experiments:
        # if we perform full grid search, we will have the same experiment
        # with process_maxtoken_only=True and process_maxtoken_only=False
        # when we have only one token
        log.warning(
            "process_maxtoken_only is True, and we have only one token, skipping"
        )
        return

    tokenizer = AutoTokenizer.from_pretrained(checkpoint)

    calib_input_params = None
    if input_tokens_type == InputTokensType.CODEPARROT_DATASET:
        calib_input_params = replace(
            CALIB_CODEPARROT_PARAMS,
            n_samples=int(
                experiment_params.get(
                    "calib_samples", CALIB_CODEPARROT_PARAMS.n_samples or 1
                )
            ),
            max_length=int(
                experiment_params.get(
                    "calib_max_length", CALIB_CODEPARROT_PARAMS.max_length
                )
            ),
        )
    model_inputs = get_calib_model_inputs(
        tokenizer,
        input_tokens_type,
        llm_dataloader_params=calib_input_params,
    )
    batch_size = int(model_inputs["input_ids"].shape[0])
    if batch_size > 1:
        if process_maxtoken_only:
            raise ValueError("maxtoken_only is not supported with multiple sequences")
        if experiment_params["get_activations_fn"] is not get_topk_activations:
            raise ValueError(
                "multiple sequences are supported only by get_topk_activations"
            )
        if not bool(model_inputs["attention_mask"].bool().all().item()):
            raise ValueError(
                "batched activation calibration currently requires equal-length, "
                "unpadded sequences; lower calib_max_length or add mask-aware "
                "reduction"
            )

    device_map = experiment_params.get("device_map", "sequential")
    dtype = experiment_params.get("dtype", "bfloat16")
    log.info("=" * 100)
    log.info(f"device_map: {device_map}")
    log.info(f"dtype: {dtype}")
    log.info("=" * 100)
    model_wrapper = ModelWrapper(checkpoint, device_map=device_map, dtype=dtype)
    model = model_wrapper._model_original
    device = next(model.parameters()).device

    model_inputs = {name: tensor.to(device) for name, tensor in model_inputs.items()}

    n_samples = experiment_params["n_samples"]

    def eval_fn(some_model):
        acc_tasks = LLM_EVAL_ACC_TASKS if EVAL_ACC else None
        eval_tasks = [
            replace(
                task,
                batch_size=eval_batch_size,
                max_length=eval_max_length,
            )
            for task in LLM_EVAL_PPL_TASKS
        ]
        return eval_ppl_and_acc(
            some_model,
            tokenizer=tokenizer,
            n_samples=n_samples,
            acc_tasks=acc_tasks,
            ppl_tasks=eval_tasks,
        )

    # TODO?: pass layer selection as a class instance
    selection_ratio = layer_selection
    if selection_ratio == "all":
        selection_ratio = 1.0
    else:
        selection_ratio = float(selection_ratio)
    la_layer_selection = SimpleLayerSelection(
        selection_ratio=selection_ratio,
        layer_type=la_layer_type,
    )

    get_activations_fn_base = experiment_params["get_activations_fn"]
    get_activations_fn_params = experiment_params["get_activations_fn_params"]
    get_weights_fn_base = experiment_params["get_weights_fn"]
    get_weights_fn_params = experiment_params["get_weights_fn_params"]

    def get_activations_fn(model_activation_data: ModelActivationData):
        return get_activations_fn_base(
            model_activation_data,
            layer_selection=la_layer_selection,
            **get_activations_fn_params,
        )

    def get_weights_fn(large_activations: list[SingleLargeActivationInfo]):
        return get_weights_fn_base(large_activations, **get_weights_fn_params)

    inference_infos = compute_la_dynamics(
        model_wrapper=model_wrapper,
        model_inputs=model_inputs,
        eval_fn=eval_fn,
        get_activations_fn=get_activations_fn,
        get_weights_fn=get_weights_fn,
        n_iterations=n_iterations,
        save_activation_mode=experiment_params.get(
            "save_activation_mode", SAVE_ACTIVATION_MODE
        ),
        transformer_block_topk_k=int(
            experiment_params.get("transformer_block_topk_k", 10)
        ),
    )

    if not SAVE_LA_INPUTS_AND_WEIGHTS:
        print("removing weights and inputs")
        for iinfo in inference_infos:
            util.remove_la_weights_and_inputs(iinfo)

    log.info("converting inference infos to serializable object")

    experiment_res = {}
    experiment_res["info"] = experiment_info
    experiment_res["inference_infos"] = inference_infos
    # experiment_res["random_inference_infos"] = random_inference_infos

    experiment_res = util.convert_to_serializable(experiment_res)

    log.info(f"Saving results to {result_fname}")
    util.save_lz4_msgpack_obj(experiment_res, result_fname)
    return result_fname
