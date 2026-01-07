import os
import time

from global_config import (
    EVAL_ACC,
    EVAL_ACC_TASKS,
    EVAL_PPL_TASKS,
    SAVE_LA_INPUTS_AND_WEIGHTS,
    TOPK_MAX_ACTIVATIONS_REMOVED,
)

import torch
from transformers import AutoTokenizer

import util
from massive_weights import (
    ModelWrapper,
    SimpleLayerSelection,
    SWlikeLayerSelection,
    SWlikeLayerTypeSelectionType,
    LALayerData,
    LayerSelection,
    SingleLargeActivationInfo,
    get_activations_info,
    InferenceInfo,
)

from util import log
from input_tokens_type import get_input_tokens, InputTokensType
from global_config import (
    EVAL_ACC_TASKS,
    EVAL_PPL_TASKS,
    SAVE_LA_INPUTS_AND_WEIGHTS,
    TOPK_MAX_ACTIVATIONS_REMOVED,
)

from eval_util import eval_ppl_and_acc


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
    algorithm_fn_dict,
    algorithm_params_dict,
    la_layers_selection: LayerSelection,
    transform_weights_fn=None,
    eval_fn=None,
    n_iterations=100,
    # randomize_activations=False,
    # randomize_weights=False,
):
    log.info("model_inputs: ", model_inputs)

    inference_infos = []
    cumulative_time_taken = 0
    start_time = time.time()

    if eval_fn is not None:
        eval_results = eval_fn(model_wrapper._model_original)

    log.info(f"algorithm_fn_dict: {algorithm_fn_dict}")
    log.info(f"algorithm_params_dict: {algorithm_params_dict}")
    get_activations_idxs_fn_base = algorithm_fn_dict["get_activations_idxs_fn"]
    process_layer_activations_fn_base = algorithm_fn_dict[
        "process_layer_activations_fn"
    ]
    get_weights_fn_base = algorithm_fn_dict["get_weights_fn"]

    get_activations_idxs_params = algorithm_params_dict.get(
        "get_activations_idxs_fn", {}
    )
    process_layer_activations_params = algorithm_params_dict.get(
        "process_layer_activations_fn", {}
    )
    get_weights_params = algorithm_params_dict.get("get_weights_fn", {})

    def get_activations_idxs_fn(layer_data: LALayerData):
        log.debug(f"get_activations_idxs_params: {get_activations_idxs_params}")
        return get_activations_idxs_fn_base(layer_data, **get_activations_idxs_params)

    def process_layer_activations_fn(layer_data: LALayerData):
        log.debug(
            f"process_layer_activations_params: {process_layer_activations_params}"
        )
        return process_layer_activations_fn_base(
            layer_data, **process_layer_activations_params
        )

    def get_weights_fn(large_activations: list[SingleLargeActivationInfo]):
        log.debug(f"get_weights_params: {get_weights_params}")
        return get_weights_fn_base(large_activations, **get_weights_params)

    activation_info = get_activations_info(
        model_wrapper=model_wrapper,
        model_inputs=model_inputs,
        get_activations_idxs_fn=get_activations_idxs_fn,
        process_layer_activations_fn=process_layer_activations_fn,
        # la_layers_config=la_layers_config,
        la_layers_selection=la_layers_selection,
    )

    # working with a single batch only is supported
    input_tokens_as_list = model_inputs["input_ids"][0].tolist()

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
            get_activations_idxs_fn=get_activations_idxs_fn,
            process_layer_activations_fn=process_layer_activations_fn,
            la_layers_selection=la_layers_selection,
        )

        # TODO: we might want to randomize activations and perform the rest of the
        # algorithm as usual
        # if randomize_activations:
        #     for la in activation_info.large_activations:
        #         rand_idx = torch.randint(0, la.full_weight_shape[-1], (1,))
        #         la.idx[-1] = rand_idx

        # WARNING: we assume that the first large activation is the max activation
        log.info(
            f"largest activation on specified layers: {activation_info.large_activations[0]}"
        )
        new_weights_to_remove = get_weights_fn(activation_info.large_activations)
        n_weights_removed_total += len(new_weights_to_remove)

        if transform_weights_fn is None:
            log.warning("transform_weights_fn is None, using default remove_weights")
            transform_weights_fn = model_wrapper.remove_weights

        transform_weights_fn(new_weights_to_remove)

        eval_results = None
        if eval_fn is not None:
            eval_results = eval_fn(model_wrapper._model_original)

        # we count activations given that
        # 1. they can be repeated
        # 2. we can skip some activations from activation_info.large_activations during weights selection
        for wi in new_weights_to_remove:
            activation_descr = (wi.layer_name, wi.activation_idx)
            modified_activations.add(activation_descr)
            modified_activations_total.add(activation_descr)

        log.info(f"===== n_weights_removed_total: {n_weights_removed_total} =====")
        cumulative_time_taken = time.time() - start_time
        log.info(f"n_modified_activations: {len(modified_activations)} =====")
        log.info(
            f"===== n_modified_activations_total: {len(modified_activations_total)} ====="
        )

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
    results_dir: str = "results",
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
    if "k_weights_per_iteration" in experiment_params:
        w_per_iter = experiment_params["k_weights_per_iteration"]
        n_iterations = min(n_iterations, TOPK_MAX_ACTIVATIONS_REMOVED // w_per_iter)

    log.info(f"n_iterations: {n_iterations}")
    result_fname = f"{results_dir}/{fname_base}.msgpack.lz4"

    if os.path.exists(result_fname):
        log.info(f"Skipping experiment because {result_fname} already exists")
        return

    process_maxtoken_only = experiment_params["algorithm_params"]

    single_token = (
        input_tokens_type == InputTokensType.BOS_OR_0
        or input_tokens_type == InputTokensType.BOS_OR_EOS_OR_0
    )

    # TODO? handle bos_or_0 == bos_or_eos_or_0, and skip repeated experiments in such cases.
    # For now, we just don't include BOS_OR_EOS_OR_0 in the grid search
    if single_token and not process_maxtoken_only and skip_repeated_experiments:
        # if we perform full grid search, we will have the same experiment
        # with process_maxtoken_only=True and process_maxtoken_only=False
        # when we have only one token
        log.warning(
            "process_maxtoken_only is True, and we have only one token, skipping"
        )
        return

    tokenizer = AutoTokenizer.from_pretrained(checkpoint)

    input_tokens = get_input_tokens(tokenizer, input_tokens_type)

    model_wrapper = ModelWrapper(checkpoint, device_map="sequential")
    model = model_wrapper._model_original
    device = next(model.parameters()).device

    input_tokens_tensor = torch.tensor([input_tokens], device=device)
    model_inputs = {"input_ids": input_tokens_tensor}

    n_samples = experiment_params["n_samples"]

    def eval_fn(some_model):
        acc_tasks = EVAL_ACC_TASKS if EVAL_ACC else None
        return eval_ppl_and_acc(
            some_model,
            tokenizer=tokenizer,
            n_samples=n_samples,
            acc_tasks=acc_tasks,
            ppl_tasks=EVAL_PPL_TASKS,
        )

    la_dynamics_args = {**experiment_params}
    del la_dynamics_args["n_samples"]
    del la_dynamics_args["model"]
    del la_dynamics_args["input_tokens_type"]
    del la_dynamics_args["la_layer_type"]
    del la_dynamics_args["block_selection"]
    del la_dynamics_args["algorithm"]
    del la_dynamics_args["algorithm_params"]
    del la_dynamics_args["dtype"]

    # TODO?: pass layer selection as a class instance
    if isinstance(layer_selection, str) and "swlike" in layer_selection:
        if "maxlayertype" in layer_selection:
            selection_type = SWlikeLayerTypeSelectionType.MAX_LAYER_TYPE_ONLY
        elif "all" in layer_selection:
            selection_type = SWlikeLayerTypeSelectionType.ALL_LAYER_TYPES
        else:
            raise ValueError(f"Invalid layer selection: {layer_selection}")
        la_layer_selection = SWlikeLayerSelection(
            selection_type=selection_type,
            layer_type=la_layer_type,
        )
    else:
        selection_ratio = layer_selection
        if selection_ratio == "all":
            selection_ratio = 1.0
        else:
            selection_ratio = float(selection_ratio)
        la_layer_selection = SimpleLayerSelection(
            selection_ratio=selection_ratio,
            layer_type=la_layer_type,
        )

    la_dynamics_args["la_layers_selection"] = la_layer_selection

    algorithm_fn_dict = experiment_params["algorithm"]
    algorithm_params_dict = experiment_params["algorithm_params"]

    inference_infos = compute_la_dynamics(
        model_wrapper=model_wrapper,
        model_inputs=model_inputs,
        eval_fn=eval_fn,
        algorithm_fn_dict=algorithm_fn_dict,
        algorithm_params_dict=algorithm_params_dict,
        **la_dynamics_args,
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
    util.save_experiment_data(experiment_res, result_fname)
