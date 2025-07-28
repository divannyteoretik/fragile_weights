import os

from transformers import AutoModelForCausalLM, AutoTokenizer, Gemma3ForCausalLM
from datasets import load_dataset
import torch
import msgpack
from util import convert_to_serializable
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
    LALayersConfig,
)
from w_transform_algorithms import (
    get_activation_dynamics_topk_weights,
    get_activation_dynamics_massive_weights,
    get_activation_dynamics_maxinput_weights,
    get_activation_dynamics_maxinputglobal_weights,
    get_activation_dynamics_topkglobal_weights,
    get_activation_dynamics_zeroing_topkactivations_weights,
)
from massive_weights import compute_random_dynamics

import massive_weights
from util import get_collate_fn_codeparrot, compute_perplexity

SAVE_LA_INPUTS_AND_WEIGHTS = False

N_SAMPLES = 5
N_ITERATIONS = 50
CPU_ONLY = False

MODEL_LIST = [
    # "facebook/opt-1.3b",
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
    "microsoft/Phi-3-mini-4k-instruct",
    # "microsoft/Phi-3-medium-128k-instruct",
    # # require license
    # "meta-llama/Llama-2-13b-hf",
    # "meta-llama/Llama-3.2-1B",
    # "meta-llama/Llama-4-Scout-17B-16E",
    # "mistralai/Mistral-7B-v0.1",
    # "mistralai/Mixtral-8x7B-v0.1",
    # "google/gemma-7b",
    # "google/gemma-2b",
    # "google/gemma-3-1b-it",
    # # "google/gemma-3-1b-pt", # gives nan, see https://huggingface.co/google/gemma-3-1b-pt/discussions/8
    # "google/gemma-3-1b-pt-qat-q4_0-gguf",
]

EVAL_ACC_TASKS = ["arc_challenge", "arc_easy", "piqa", "winogrande", "boolq"]
EVAL_PPL_TASKS = [
    {"dataset": "emozilla/pg19", "dataset_field": "text", "limit": N_SAMPLES},
    # {"dataset": "allenai/c4", "dataset_subset": "en", "dataset_field": "text", "limit": N_SAMPLES},
    {
        "dataset": "codeparrot/codeparrot-clean-valid",
        "dataset_field": "content",
        "dataset_partition": "train",
        "limit": N_SAMPLES,
    },
]


def remove_la_weights_and_inputs(inference_info):
    for large_activation in inference_info.activation_info.large_activations:
        large_activation.inputs = None
        large_activation.weights = None


def get_maxactivation_dynamics(experiment_info):
    print(experiment_info)
    checkpoint = experiment_info["checkpoint"]
    experiment_name = experiment_info["fname"]
    getinfo_fn = experiment_info["algorithm"]
    getinfo_fn_args = experiment_info["algorithm_args"]

    checkpoint_name = checkpoint.replace("/", "_")
    result_fname = f"inference_infos__{checkpoint_name}__{experiment_name}.msgpack.lz4"
    if os.path.exists(result_fname):
        print(f"Skipping {checkpoint} because {result_fname} already exists")
        return

    print(f"Processing {checkpoint}")

    tokenizer = AutoTokenizer.from_pretrained(checkpoint)

    model = util.load_model(checkpoint, device_map="sequential")
    model.eval()
    model.requires_grad_(False)
    model_wrapper = ModelWrapper(model)

    device = next(model.parameters()).device

    # bos_or_eos_or_0 = tokenizer.bos_token_id or tokenizer.eos_token_id or 0
    # input_tokens = [bos_or_eos_or_0] + [*range(20)]
    bos_or_0 = tokenizer.bos_token_id or 0
    eos_or_0 = tokenizer.eos_token_id or 0
    input_tokens = [bos_or_0, eos_or_0] + [*range(20)]

    input_tokens_tensor = torch.tensor([input_tokens], device=device)
    model_inputs = {"input_ids": input_tokens_tensor}

    def eval_fn(model):
        log.info("performing evaluation")
        ppl_results = {}
        for task in EVAL_PPL_TASKS:
            ppl_results[task["dataset"]] = compute_perplexity(model, tokenizer, **task)
        mean_ppl = sum(ppl_results.values()) / len(ppl_results)
        log.info(f"============= mean_ppl: {mean_ppl}")

        # tasks from the "House of cards: Massive weights..." paper
        tasks = ["arc_challenge", "arc_easy", "piqa", "winogrande", "boolq"]
        # tasks = ["arc_challenge"]
        arc_results = util.eval_tasks(model, tasks, limit=N_SAMPLES)

        acc_results_short = {t: arc_results["results"][t]["acc,none"] for t in tasks}
        mean_acc = sum(acc_results_short.values()) / len(acc_results_short)
        log.info(f"============= mean_acc: {mean_acc}")
        res = {
            "ppl": ppl_results,
            "acc": acc_results_short,
        }
        log.info(f"============= eval results: {res}")
        return res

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
            remove_la_weights_and_inputs(iinfo)

    print("converting inference infos to serializable object")

    experiment_res = {}
    experiment_res["info"] = experiment_info
    experiment_res["inference_infos"] = inference_infos
    # experiment_res["random_inference_infos"] = random_inference_infos

    experiment_res = convert_to_serializable(experiment_res)
    # print(experiment_res)

    print(f"Saving results to {result_fname}")
    # TODO: pack experiment params with the experiment info
    with open(result_fname, "wb") as f:
        msg_packed = msgpack.packb(experiment_res)
        msg_compressed = lz4.frame.compress(msg_packed)
        f.write(msg_compressed)


if __name__ == "__main__":
    # n_iterations = 10
    n_iterations = N_ITERATIONS

    topk_k_per_iter_arr = [
        # 1,
        # 10,
        20,
        # 100,
        # 500,
        # 1000,
        # 2000, 4000, 8000
    ]
    massive_weights_k_per_iter_arr = [
        1,
        # 2, 3
    ]
    experiments = []

    layer_selection_the_first_layer = BlockSelection(
        type=BlockSelectionType.HOOK, idxs=[0]
    )
    layer_selection_2_first_layers = BlockSelection(
        type=BlockSelectionType.HOOK, idxs=[0, 1]
    )
    layer_selection_3_first_layers = BlockSelection(
        type=BlockSelectionType.HOOK, idxs=[0, 1, 2]
    )
    layer_selection_5_first_layers = BlockSelection(
        type=BlockSelectionType.HOOK, idxs=[0, 1, 2, 3, 4]
    )
    layer_selection_10_first_layers = BlockSelection(
        type=BlockSelectionType.HOOK, idxs=[*range(10)]
    )
    layer_selection_3_last_layers = BlockSelection(
        type=BlockSelectionType.HOOK, idxs=[-3, -2, -1]
    )
    layer_selection_all_but_3_last_layers = BlockSelection(
        type=BlockSelectionType.SKIP, idxs=[-3, -2, -1]
    )
    layer_selection_all_layers = None

    layer_type = (
        LALayerType._UNUSED
        # linear layers
        # | LALayerType.ATTN_OUT
        # | LALayerType.ATTN_V
        # # | LALayerType.ATTN_Q
        # # | LALayerType.ATTN_K
        # | LALayerType.MLP_UP
        # | LALayerType.MLP_DOWN
        # | LALayerType.MLP_GATE
        # layernorms
        | LALayerType.POST_ATTN_NORM
        | LALayerType.INPUT_NORM
        # | LALayerType.PRE_FEEDFORWARD_NORM
        # | LALayerType.POST_FEEDFORWARD_NORM
        # | LALayerType.K_NORM
        # | LALayerType.Q_NORM
    )

    la_blocks_selection_dict = {
        # "qwen": BlockSelection(type=BlockSelectionType.HOOK, idxs=[*range(28)]),
        # "all_layers": layer_selection_all_layers,
        # "the_first_layer": layer_selection_the_first_layer,
        # "2_first_layers": layer_selection_2_first_layers,
        # "3_first_layers": layer_selection_3_first_layers,
        # "5_first_layers": layer_selection_5_first_layers,
        "10_first_layers": layer_selection_10_first_layers,
        "3_last_layers": layer_selection_3_last_layers,
        "all_but_3_last_layers": layer_selection_all_but_3_last_layers,
    }

    topk_fn_dict = {
        "zeroing_topkactivations": get_activation_dynamics_zeroing_topkactivations_weights,
        "topk_global": get_activation_dynamics_topkglobal_weights,
        "topk": get_activation_dynamics_topk_weights,
        "maxinput": get_activation_dynamics_maxinput_weights,
        "massive": get_activation_dynamics_massive_weights,
        # "maxinput_global": get_activation_dynamics_maxinputglobal_weights,
    }
    for algorithm_name, algorithm_fn in topk_fn_dict.items():
        for lc_name, block_selection in la_blocks_selection_dict.items():
            layers_config = LALayersConfig(
                layer_type=layer_type, block_selection=block_selection
            )
            for k_per_iter in topk_k_per_iter_arr:
                experiment_name = f"{algorithm_name}__{k_per_iter}_per_iter__{n_iterations}_iter__{lc_name}"
                experiment_info = {
                    "fname": experiment_name,
                    "n_iterations": n_iterations,
                    "algorithm": algorithm_fn,
                    "layers_config": layers_config,
                    "algorithm_str": algorithm_name,
                    "algorithm_args": {
                        # "k_activations_per_iteration": k_per_iter,
                        # "k_weights_per_iteration": k_per_iter,
                        "n_iterations": n_iterations,
                        "la_layers_config": layers_config,
                        # "transform_weights_fn": model_wrapper.remove_weights,
                    },
                }
                if "topk_global" in algorithm_name or algorithm_name == "topk":
                    experiment_info["algorithm_args"]["k_weights_per_iteration"] = (
                        k_per_iter
                    )
                    experiment_info["algorithm_args"]["k_activations_per_iteration"] = (
                        100
                    )
                if "zeroing" in algorithm_name:
                    experiment_info["algorithm_args"]["k_activations_per_iteration"] = (
                        k_per_iter
                    )
                experiments.append(experiment_info)

    for checkpoint in MODEL_LIST:
        for experiment_info in experiments:
            experiment_info["checkpoint"] = checkpoint
            get_maxactivation_dynamics(experiment_info)
