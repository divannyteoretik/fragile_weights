import os
import enum

from transformers import AutoTokenizer
import torch
import msgpack
import lz4.frame

import dotenv
from util import log
import util


dotenv.load_dotenv()

from massive_weights import (
    ModelWrapper,
    LALayerType,
    BlockSelectionType,
    BlockSelection,
    SimpleBlockSelection,
    LALayersConfig,
)
from w_transform_algorithms import (
    get_activation_dynamics_topk_weights,
    get_activation_dynamics_remove_rows,
    get_activation_dynamics_maxinput_weights,
    get_activation_dynamics_maxinputglobal_weights,
    get_activation_dynamics_topkglobal_weights,
    get_activation_dynamics_zeroing_topkactivations_weights,
)
from massive_weights import compute_random_dynamics

import massive_weights
from eval_util import eval_ppl_and_acc

SAVE_LA_INPUTS_AND_WEIGHTS = False

# We select K1 topk activations first, then K2 topk weights based on those activations
# We might want to use K1 > K2 when K2 is small (say, K2=1). For example, if we take
# top-k weights based on their influence, some smaller activation (not the largest one) might
# have weights with larger influence.
# I don't know which selection strategy is better: remove weights from largest activations,
# or remove weights with largest influcence, but the below parameter was intended to be used
# as K1
TOPK_ACTIVATIONS_PER_ITER = 100

# max activations removed in total, over N_ITERATIONS
# TODO: add this to the grid search?
TOPK_MAX_ACTIVATIONS_REMOVED = 10000


class InputTokensType(enum.Enum):
    BOS_OR_0 = enum.auto()
    BOS_OR_EOS_OR_0 = enum.auto()
    BOS_OR_0_THEN_BOS_OR_0 = enum.auto()
    BOS_OR_0_THEN_EOS_OR_0 = enum.auto()
    BOS_OR_0_THEN_EOS_OR_0_THEN_RANGE20 = enum.auto()
    BOS_OR_0_THEN_RANGE20_THEN_EOS_OR_0 = enum.auto()


MODEL_LIST = [
    # "openai/gpt-oss-20b",
    # "HuggingFaceTB/SmolLM2-135M",
    # "HuggingFaceTB/SmolLM2-1.7B",
    # "HuggingFaceTB/SmolLM3-3B-Base"
    # "facebook/opt-125m",
    # "facebook/opt-1.3b",
    # "gpt2",
    # "Qwen/Qwen3-0.6B",
    # "Qwen/Qwen3-1.7B",
    # "Qwen/Qwen3-8B",
    # "Qwen/Qwen3-14B",
    # "Qwen/Qwen3-32B",
    # "allenai/OLMo-1B-0724-hf",
    # # "allenai/OLMo-7B-0724-hf",
    # "microsoft/Phi-3-mini-4k-instruct",
    # "microsoft/Phi-3-medium-128k-instruct",
    # # require license
    # "meta-llama/Llama-2-13b-hf",
    # "meta-llama/Llama-3.2-1B",
    # "meta-llama/Llama-4-Scout-17B-16E",
    # "mistralai/Mistral-7B-v0.1",
    # "mistralai/Mixtral-8x7B-v0.1",
    # "google/gemma-7b",
    # "google/gemma-2b",
    # "google/gemma-2-2b-it",
    "google/gemma-3-1b-it",
    # # "google/gemma-3-1b-pt", # gives nan, see https://huggingface.co/google/gemma-3-1b-pt/discussions/8
    # "google/gemma-3-1b-pt-qat-q4_0-gguf",
]

# TODO: move to config
EVAL_ACC = True
# tasks from the "House of cards: Massive weights..." paper
EVAL_ACC_TASKS = ["arc_challenge", "arc_easy", "piqa", "winogrande", "boolq"]
# C4 and PG19 are also from the "House of cards: Massive weights..." paper
# codeparrot just for testing (it's small)
EVAL_PPL_TASKS = [
    {"dataset_name": "emozilla/pg19", "dataset_field": "text"},
    # {"dataset_name": "allenai/c4", "dataset_subset": "en", "dataset_field": "text"},
    {
        "dataset_name": "codeparrot/codeparrot-clean-valid",
        "dataset_field": "content",
        "dataset_partition": "train",
    },
]


def get_maxactivation_dynamics(experiment_info, skip_repeated_experiments=True):
    print(experiment_info)
    # fname_base = experiment_info["experiment_str"]

    # To have shorter file names (otherwise FS won't allow us to create them)
    # hash(exp_params) would give us shorter names with arbitrary number of params,
    # but I prefer to have readable fnames
    # Be aware that long model names will make fnames too long (>255 chars)
    short_params_dict = {
        "k_weights_per_iteration": "w_per_iter",
        "k_activations_per_iteration": "la_per_iter",
        "la_layer_type": "la_layers",
        "block_selection": "blocks",
        "input_tokens_type": "input",
        "process_maxtoken_only": "maxtoken_only",
        "n_iterations": "n_iters",
    }

    short_named_params = {}
    named_params = experiment_info["experiment_params_names"]
    for k, v in named_params.items():
        if k in short_params_dict:
            k = short_params_dict[k]
        short_named_params[k] = v

    experiment_str_parts = map(lambda x: f"{x[0]}={x[1]}", short_named_params.items())
    fname_base = "__".join(sorted(experiment_str_parts))
    log.info(f"fname_base: {fname_base}")
    experiment_params = experiment_info["experiment_params"]
    log.info(f"Processing {experiment_params}")

    checkpoint = experiment_params["model"]
    la_layer_type = experiment_params["la_layer_type"]
    block_selection = experiment_params["block_selection"]
    input_tokens_type = experiment_params["input_tokens_type"]

    n_iterations = experiment_params["n_iterations"]
    if "k_weights_per_iteration" in experiment_params:
        w_per_iter = experiment_params["k_weights_per_iteration"]
        n_iterations = min(n_iterations, TOPK_MAX_ACTIVATIONS_REMOVED // w_per_iter)

    log.info(f"n_iterations: {n_iterations}")
    result_fname = f"{fname_base}.msgpack.lz4"

    if os.path.exists(result_fname):
        log.info(f"Skipping {checkpoint} because {result_fname} already exists")
        return

    process_maxtoken_only = experiment_params["process_maxtoken_only"]

    single_token = (
        input_tokens_type == InputTokensType.BOS_OR_0
        or input_tokens_type == InputTokensType.BOS_OR_EOS_OR_0
    )

    # TODO? handle bos_or_0 == bos_or_eos_or_0, and skip repeated experiments in such cases.
    # For now, we just don't include BOS_OR_EOS_OR_0 in the grid search
    if single_token and process_maxtoken_only and skip_repeated_experiments:
        # if we perform full grid search, we will have the same experiment
        # with process_maxtoken_only=True and process_maxtoken_only=False
        # when we have only one token
        log.warning(
            "process_maxtoken_only is True, and we have only one token, skipping"
        )
        return

    tokenizer = AutoTokenizer.from_pretrained(checkpoint)

    bos_or_0 = tokenizer.bos_token_id or 0
    eos_or_0 = tokenizer.eos_token_id or 0
    bos_or_eos_or_0 = tokenizer.bos_token_id or tokenizer.eos_token_id or 0

    if input_tokens_type == InputTokensType.BOS_OR_0:
        input_tokens = [bos_or_0]
    elif input_tokens_type == InputTokensType.BOS_OR_EOS_OR_0:
        input_tokens = [bos_or_eos_or_0]
    elif input_tokens_type == InputTokensType.BOS_OR_0_THEN_BOS_OR_0:
        input_tokens = [bos_or_0, bos_or_0]
    elif input_tokens_type == InputTokensType.BOS_OR_0_THEN_EOS_OR_0:
        input_tokens = [bos_or_0, eos_or_0]
    elif input_tokens_type == InputTokensType.BOS_OR_0_THEN_EOS_OR_0_THEN_RANGE20:
        input_tokens = [bos_or_0, eos_or_0] + [*range(20)]
    elif input_tokens_type == InputTokensType.BOS_OR_0_THEN_RANGE20_THEN_EOS_OR_0:
        input_tokens = [bos_or_0] + [*range(20)] + [eos_or_0]
    else:
        raise ValueError(f"Unsupported input tokens type: {input_tokens_type}")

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

    getinfo_fn_args = {**experiment_params}
    del getinfo_fn_args["n_samples"]
    del getinfo_fn_args["model"]
    del getinfo_fn_args["input_tokens_type"]
    del getinfo_fn_args["la_layer_type"]
    del getinfo_fn_args["block_selection"]
    del getinfo_fn_args["algorithm"]
    del getinfo_fn_args["dtype"]

    la_layers_config = LALayersConfig(
        layer_type=experiment_params["la_layer_type"],
        block_selection=block_selection.get_block_selection(model_wrapper),
    )
    getinfo_fn_args["la_layers_config"] = la_layers_config
    getinfo_fn = experiment_params["algorithm"]

    inference_infos = getinfo_fn(
        model_wrapper=model_wrapper,
        model_inputs=model_inputs,
        eval_fn=eval_fn,
        **getinfo_fn_args,
    )

    # random_inference_infos = {}
    # model = load_model(checkpoint)
    # rand_iinfo = compute_random_dynamics(
    #     model,
    #     model_inputs,
    #     inference_infos,
    #     eval_fn=eval_fn,
    #     seed=0,
    #     randomize_first_dim=True,
    #     randomize_second_dim=False,
    # )
    # random_inference_infos["rand_activations_same_weights"] = rand_iinfo

    # rand_iinfo = compute_random_dynamics(
    #     model,
    #     model_inputs,
    #     inference_infos,
    #     eval_fn=eval_fn,
    #     seed=0,
    #     randomize_first_dim=False,
    #     randomize_second_dim=True,
    # )
    # random_inference_infos["rand_weights_same_activations"] = rand_iinfo

    # rand_iinfo = compute_random_dynamics(
    #     model,
    #     model_inputs,
    #     inference_infos,
    #     eval_fn=eval_fn,
    #     seed=0,
    #     randomize_first_dim=True,
    #     randomize_second_dim=True,
    # )
    # random_inference_infos["rand_activations_rand_weights"] = rand_iinfo

    if not SAVE_LA_INPUTS_AND_WEIGHTS:
        print("removing weights and inputs")
        for iinfo in inference_infos:
            util.remove_la_weights_and_inputs(iinfo)

    print("converting inference infos to serializable object")

    experiment_res = {}
    experiment_res["info"] = experiment_info
    experiment_res["inference_infos"] = inference_infos
    # experiment_res["random_inference_infos"] = random_inference_infos

    experiment_res = util.convert_to_serializable(experiment_res)
    # print(experiment_res)

    print(f"Saving results to {result_fname}")
    # TODO: pack experiment params with the experiment info
    with open(result_fname, "wb") as f:
        msg_packed = msgpack.packb(experiment_res)
        msg_compressed = lz4.frame.compress(msg_packed)
        f.write(msg_compressed)


# to estimate the number of experiments
def nothing(experiment_info):
    pass


if __name__ == "__main__":
    model_dict = {m.replace("/", "_"): m for m in MODEL_LIST}

    n_iterations_arr = [
        # 1,
        10,
        # 50,
        # 100,
    ]

    n_samples_arr = [
        # 1,
        10,
        # 50,
        100,
        1000,
    ]

    topk_k_per_iter_arr = [
        # 1,
        10,
        # 20,
        # 100,
        # 500,
        # 1000,
    ]
    massive_weights_k_per_iter_arr = [1, 2, 5]
    # experiments = []

    # layer_type = (
    #     LALayerType._UNUSED
    #     # linear layers
    #     # | LALayerType.ATTN_OUT
    #     # | LALayerType.ATTN_V
    #     # # | LALayerType.ATTN_Q
    #     # # | LALayerType.ATTN_K
    #     # | LALayerType.MLP_UP
    #     # | LALayerType.MLP_DOWN
    #     # | LALayerType.MLP_GATE
    #     # layernorms
    #     | LALayerType.POST_ATTN_NORM
    #     | LALayerType.INPUT_NORM
    #     | LALayerType.PRE_FEEDFORWARD_NORM
    #     | LALayerType.POST_FEEDFORWARD_NORM
    #     | LALayerType.K_NORM
    #     | LALayerType.Q_NORM
    # )

    layer_type_postattn_norms_only = LALayerType.POST_ATTN_NORM

    layer_type_norms_only = (
        LALayerType._UNUSED
        | LALayerType.POST_ATTN_NORM
        | LALayerType.INPUT_NORM
        | LALayerType.PRE_FEEDFORWARD_NORM
        | LALayerType.POST_FEEDFORWARD_NORM
        | LALayerType.K_NORM
        | LALayerType.Q_NORM
    )

    layer_type_linear_only = (
        LALayerType._UNUSED
        | LALayerType.ATTN_OUT
        | LALayerType.ATTN_V
        # | LALayerType.ATTN_Q
        # | LALayerType.ATTN_K
        | LALayerType.MLP_UP
        | LALayerType.MLP_DOWN
        | LALayerType.MLP_GATE
    )

    layer_type_all = layer_type_norms_only | layer_type_linear_only

    layer_type_dict = {
        "all": layer_type_all,
        # "postattn_norms_only": layer_type_postattn_norms_only,
        "norms_only": layer_type_norms_only,
        # "linear_only": layer_type_linear_only,
    }

    la_blocks_selection_dict = {
        # "10_first": SimpleBlockSelection(n_hooked_blocks=10),
        # "0.3": SimpleBlockSelection(hooked_ratio=0.3),
        "0.5": SimpleBlockSelection(hooked_ratio=0.5),
        # "0.7": SimpleBlockSelection(hooked_ratio=0.7),
        # "all": SimpleBlockSelection(hooked_ratio=1.0),
    }

    input_tokens_type_dict = {
        # "bos": InputTokensType.BOS_OR_0,
        # "bos_bos": InputTokensType.BOS_OR_0_THEN_BOS_OR_0,
        # "bos_eos": InputTokensType.BOS_OR_0_THEN_EOS_OR_0,
        "bos_eos_r20": InputTokensType.BOS_OR_0_THEN_EOS_OR_0_THEN_RANGE20,
        # "bos_range20_eos": InputTokensType.BOS_OR_0_THEN_RANGE20_THEN_EOS_OR_0,
    }

    maxtoken_only_arr = [
        True,
        # False,
    ]

    zeroing_algorithm_dict = {
        "zeroing_topk_la": get_activation_dynamics_zeroing_topkactivations_weights,
    }

    topk_activations_algorithm_dict = {
        "topk_global": get_activation_dynamics_topkglobal_weights,
        "topk": get_activation_dynamics_topk_weights,
        "maxinput": get_activation_dynamics_maxinput_weights,
        "maxinput_global": get_activation_dynamics_maxinputglobal_weights,
    }

    # something like massive weights, but it might not be exactly the same
    # that's why we don't use the same name
    remove_rows_algorithm_dict = {
        "remove_rows": get_activation_dynamics_remove_rows,
    }

    dtype_dict = {
        "bf16": torch.bfloat16,
        # "fp32": torch.float32,
    }

    base_grid_search_dict = {
        "model": model_dict,
        "n_iterations": n_iterations_arr,
        "n_samples": n_samples_arr,
        "la_layer_type": layer_type_dict,
        "block_selection": la_blocks_selection_dict,
        "input_tokens_type": input_tokens_type_dict,
        "process_maxtoken_only": maxtoken_only_arr,
        "dtype": dtype_dict,
    }

    zeroing_grid_search_dict = {
        **base_grid_search_dict,
        "algorithm": zeroing_algorithm_dict,
        "k_activations_per_iteration": topk_k_per_iter_arr,
    }

    topk_grid_search_dict = {
        **base_grid_search_dict,
        "algorithm": topk_activations_algorithm_dict,
        "k_weights_per_iteration": topk_k_per_iter_arr,
        "k_activations_per_iteration": [TOPK_ACTIVATIONS_PER_ITER],
    }

    remove_rows_grid_search_dict = {
        **base_grid_search_dict,
        "algorithm": remove_rows_algorithm_dict,
        "k_activations_per_iteration": topk_k_per_iter_arr,
    }

    # try to remove minimal amount of weight so they become zeroed, on topk activations
    util.grid_search_named(zeroing_grid_search_dict, nothing)
    util.grid_search_named(zeroing_grid_search_dict, get_maxactivation_dynamics)

    # select top-N activations and remove top-K weights on them
    util.grid_search_named(topk_grid_search_dict, nothing)
    # util.grid_search_named(topk_grid_search_dict, get_maxactivation_dynamics)

    # remove whole activation rows
    util.grid_search_named(remove_rows_grid_search_dict, nothing)
    # util.grid_search_named(remove_rows_grid_search_dict, get_maxactivation_dynamics)
