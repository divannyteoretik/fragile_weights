import dataclasses
import os

from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
import torch
import msgpack
from util import convert_to_primitive
from functools import partial
import lz4.frame

from massive_weights import (
    get_activation_dynamics_topk_weights,
    get_activation_dynamics_massive_weights,
    get_activation_dynamics_maxinput_weights,
    get_activation_dynamics_maxinputglobal_weights,
    get_activation_dynamics_topkglobal_weights,
    get_activation_dynamics_zeroing_topkactivations_weights,
)

from util import get_collate_fn_codeparrot, compute_perplexity

MODEL_LIST = [
    "facebook/opt-1.3b",
    "HuggingFaceTB/SmolLM2-135M",
    "HuggingFaceTB/SmolLM2-1.7B",
    "facebook/opt-125m",
    "facebook/opt-1.3b",
    "gpt2",
    "Qwen/Qwen3-1.7B",
    "allenai/OLMo-1B-0724-hf",
    # "allenai/OLMo-7B-0724-hf",
    "microsoft/Phi-3-mini-4k-instruct",
]

dataset = load_dataset("codeparrot/codeparrot-clean-valid")["train"]
dataset_for_eval = dataset.train_test_split(test_size=100, seed=42)["test"]


def get_maxactivation_dynamics(checkpoint, experiment_info):
    print(experiment_info)
    # TODO: make it a function parameter
    experiment_name = experiment_info["experiment_name"]
    getinfo_fn = experiment_info["getinfo_fn"]
    getinfo_fn_args = experiment_info["getinfo_fn_args"]

    checkpoint_name = checkpoint.replace("/", "_")
    result_fname = f"inference_infos_{checkpoint_name}__{experiment_name}.msgpack.lz4"
    if os.path.exists(result_fname):
        print(f"Skipping {checkpoint} because {result_fname} already exists")
        return

    print(f"Processing {checkpoint}")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint,
        # torch_dtype=torch.float16,
        device_map="auto",
    )
    model.eval()
    model.requires_grad_(False)

    if (
        "gpt2" in checkpoint.lower() or "smol" in checkpoint.lower()
    ) and not tokenizer.pad_token:
        print("Setting GPT2 pad_token to eos_token")
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = model.config.eos_token_id

    device = next(model.parameters()).device

    bos_or_eos_or_0 = tokenizer.bos_token_id or tokenizer.eos_token_id or 0
    input_tokens = [bos_or_eos_or_0] + [*range(20)]
    input_tokens_tensor = torch.tensor([input_tokens], device=device)
    model_inputs = {"input_ids": input_tokens_tensor}

    def eval_fn(model, model_inputs):
        print("Computing perplexity")
        return compute_perplexity(
            model, dataset_for_eval, get_collate_fn_codeparrot(tokenizer)
        )

    inference_infos = getinfo_fn(
        model=model, model_inputs=model_inputs, eval_fn=eval_fn, **getinfo_fn_args
    )
    print("converting inference infos to primitive types")
    inference_infos = convert_to_primitive(inference_infos)

    experiment_res = {}
    del experiment_info["getinfo_fn"]
    experiment_res["info"] = experiment_info
    experiment_res["inference_infos"] = inference_infos

    print(f"Saving results to {result_fname}")
    # TODO: pack experiment params with the experiment info
    with open(result_fname, "wb") as f:
        msg_packed = msgpack.packb(experiment_res)
        msg_compressed = lz4.frame.compress(msg_packed)
        f.write(msg_compressed)


if __name__ == "__main__":
    n_iterations = 10
    topk_k_per_iter_arr = [
        1,
        10,
        100,
        1000,
        # 2000, 4000, 8000
    ]
    massive_weights_k_per_iter_arr = [
        1,
        # 2, 3
    ]
    experiments = []

    skip_last_layers_arr = [7, 0.1, 0]

    topk_fn_dict = {
        "topk": get_activation_dynamics_topk_weights,
        "topk_global": get_activation_dynamics_topkglobal_weights,
        "maxinput": get_activation_dynamics_maxinput_weights,
        "zeroing_topkactivations": get_activation_dynamics_zeroing_topkactivations_weights,
        # "maxinput_global": get_activation_dynamics_maxinputglobal_weights,
    }
    for exp_type, topk_function in topk_fn_dict.items():
        for skip_last_layers in skip_last_layers_arr:
            for k_per_iter in topk_k_per_iter_arr:
                experiment_name = f"{exp_type}__{k_per_iter}_per_iter__{n_iterations}_iter__skip_{skip_last_layers}"
                experiment_info = {
                    "experiment_name": experiment_name,
                    "getinfo_fn": topk_function,
                    "getinfo_fn_args": {
                        "k_per_iteration": k_per_iter,
                        "n_iterations": n_iterations,
                        "skip_last_layers": skip_last_layers,
                    },
                }
                experiments.append(experiment_info)

    massive_weights_fn_arr = [get_activation_dynamics_massive_weights]
    for massive_weights_fn in massive_weights_fn_arr:
        for skip_last_layers in skip_last_layers_arr:
            for k_per_iter in massive_weights_k_per_iter_arr:
                experiment_name = f"massive__{k_per_iter}_per_iter__{n_iterations}_iter__skip_{skip_last_layers}"
                experiment_info = {
                    "experiment_name": experiment_name,
                    "getinfo_fn": massive_weights_fn,
                    "getinfo_fn_args": {
                        "k_per_iteration": k_per_iter,
                        "n_iterations": n_iterations,
                        "skip_last_layers": skip_last_layers,
                    },
                }
                experiments.append(experiment_info)

    for checkpoint in MODEL_LIST:
        for experiment_info in experiments:
            get_maxactivation_dynamics(checkpoint, experiment_info)
