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
)

from util import get_collate_fn_codeparrot, compute_perplexity

MODEL_LIST = [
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


def get_maxactivation_dynamics(checkpoint, getinfo_fn, experiment_name):
    # TODO: make it a function parameter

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
        model=model, model_inputs=model_inputs, eval_fn=eval_fn
    )
    print("converting inference infos to primitive types")
    inference_infos_dict = convert_to_primitive(inference_infos)

    print(f"Saving results to {result_fname}")
    # TODO: pack experiment params with the experiment info
    with open(result_fname, "wb") as f:
        msg_packed = msgpack.packb(inference_infos_dict)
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
    experiments = {}

    for k_per_iter in topk_k_per_iter_arr:
        topk_experiment_name = f"topk___{k_per_iter}_per_iter___{n_iterations}_iter"
        experiments[topk_experiment_name] = partial(
            get_activation_dynamics_topk_weights,
            k_per_iteration=k_per_iter,
            n_iterations=n_iterations,
        )

        topk_global_experiment_name = (
            f"topk_global___{k_per_iter}_per_iter___{n_iterations}_iter"
        )
        experiments[topk_global_experiment_name] = partial(
            get_activation_dynamics_topkglobal_weights,
            k_per_iteration=k_per_iter,
            n_iterations=n_iterations,
        )

        maxinput_experiment_name = (
            f"maxinput___{k_per_iter}_per_iter___{n_iterations}_iter"
        )
        experiments[maxinput_experiment_name] = partial(
            get_activation_dynamics_maxinput_weights,
            k_per_iteration=k_per_iter,
            n_iterations=n_iterations,
        )

    for k_per_iter in massive_weights_k_per_iter_arr:
        massive_weights_experiment_name = (
            f"massive___{k_per_iter}_per_iter___{n_iterations}_iter"
        )
        experiments[massive_weights_experiment_name] = partial(
            get_activation_dynamics_massive_weights,
            k_per_iteration=k_per_iter,
            n_iterations=n_iterations,
        )

    for checkpoint in MODEL_LIST:
        for experiment_name, getinfo_fn in experiments.items():
            get_maxactivation_dynamics(checkpoint, getinfo_fn, experiment_name)
