import dataclasses
import os

from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
import torch
import msgpack
from util import convert_to_primitive
from functools import partial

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
dataset_for_eval = dataset.train_test_split(test_size=10, seed=42)["test"]


def get_maxactivation_dynamics(checkpoint, getinfo_fn, experiment_name):
    # TODO: make it a function parameter

    checkpoint_name = checkpoint.replace("/", "_")
    result_fname = f"inference_infos_{checkpoint_name}__{experiment_name}.msgpack"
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
    with open(result_fname, "wb") as f:
        msg_to_save = msgpack.packb(inference_infos_dict)
        f.write(msg_to_save)
    # with open(result_fname, "wb") as f:
    #     pickle.dump(inference_infos_dict, f)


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

    # experiments = {
    #     "topk___1_per_iter___10_iter": lambda model,
    #     model_inputs,
    #     eval_fn: get_activation_dynamics_topk_weights(
    #         model, model_inputs, k_per_iteration=1, eval_fn=eval_fn, n_iterations=10
    #     ),
    #     "topk___10_per_iter___10_iter": lambda model,
    #     model_inputs,
    #     eval_fn: get_activation_dynamics_topk_weights(
    #         model, model_inputs, k_per_iteration=10, eval_fn=eval_fn, n_iterations=10
    #     ),
    #     "topk___100_per_iter___10_iter": lambda model,
    #     model_inputs,
    #     eval_fn: get_activation_dynamics_topk_weights(
    #         model, model_inputs, k_per_iteration=100, eval_fn=eval_fn, n_iterations=10
    #     ),
    #     "topk___1000_per_iter___10_iter": lambda model,
    #     model_inputs,
    #     eval_fn: get_activation_dynamics_topk_weights(
    #         model, model_inputs, k_per_iteration=1000, eval_fn=eval_fn, n_iterations=10
    #     ),
    #     "topk___2000_per_iter___10_iter": lambda model,
    #     model_inputs,
    #     eval_fn: get_activation_dynamics_topk_weights(
    #         model, model_inputs, k_per_iteration=2000, eval_fn=eval_fn, n_iterations=10
    #     ),
    #     "topk___4000_per_iter___10_iter": lambda model,
    #     model_inputs,
    #     eval_fn: get_activation_dynamics_topk_weights(
    #         model, model_inputs, k_per_iteration=4000, eval_fn=eval_fn, n_iterations=10
    #     ),
    #     "topk___8000_per_iter___10_iter": lambda model,
    #     model_inputs,
    #     eval_fn: get_activation_dynamics_topk_weights(
    #         model, model_inputs, k_per_iteration=8000, eval_fn=eval_fn, n_iterations=10
    #     ),
    #     "topk_global___1_per_iter___10_iter": lambda model,
    #     model_inputs,
    #     eval_fn: get_activation_dynamics_topkglobal_weights(
    #         model, model_inputs, k_per_iteration=1, eval_fn=eval_fn, n_iterations=10
    #     ),
    #     "topk_global___10_per_iter___10_iter": lambda model,
    #     model_inputs,
    #     eval_fn: get_activation_dynamics_topkglobal_weights(
    #         model, model_inputs, k_per_iteration=10, eval_fn=eval_fn, n_iterations=10
    #     ),
    #     "topk_global___100_per_iter___10_iter": lambda model,
    #     model_inputs,
    #     eval_fn: get_activation_dynamics_topkglobal_weights(
    #         model, model_inputs, k_per_iteration=100, eval_fn=eval_fn, n_iterations=10
    #     ),
    #     "topk_global___1000_per_iter___10_iter": lambda model,
    #     model_inputs,
    #     eval_fn: get_activation_dynamics_topkglobal_weights(
    #         model, model_inputs, k_per_iteration=1000, eval_fn=eval_fn, n_iterations=10
    #     ),
    #     "topk_global___2000_per_iter___10_iter": lambda model,
    #     model_inputs,
    #     eval_fn: get_activation_dynamics_topkglobal_weights(
    #         model, model_inputs, k_per_iteration=2000, eval_fn=eval_fn, n_iterations=10
    #     ),
    #     "topk_global___4000_per_iter___10_iter": lambda model,
    #     model_inputs,
    #     eval_fn: get_activation_dynamics_topkglobal_weights(
    #         model, model_inputs, k_per_iteration=4000, eval_fn=eval_fn, n_iterations=10
    #     ),
    #     "topk_global___8000_per_iter___10_iter": lambda model,
    #     model_inputs,
    #     eval_fn: get_activation_dynamics_topkglobal_weights(
    #         model, model_inputs, k_per_iteration=8000, eval_fn=eval_fn, n_iterations=10
    #     ),
    #     # 'maxinput_global___1_per_iter___10_iter': lambda model, model_inputs, eval_fn: get_activation_dynamics_maxinputglobal_weights(model, model_inputs, k_per_iteration=1, eval_fn=eval_fn, n_iterations=10),
    #     # 'maxinput_global___10_per_iter___10_iter': lambda model, model_inputs, eval_fn: get_activation_dynamics_maxinputglobal_weights(model, model_inputs, k_per_iteration=10, eval_fn=eval_fn, n_iterations=10),
    #     # 'maxinput_global___100_per_iter___10_iter': lambda model, model_inputs, eval_fn: get_activation_dynamics_maxinputglobal_weights(model, model_inputs, k_per_iteration=100, eval_fn=eval_fn, n_iterations=10),
    #     "maxinput___1_per_iter___10_iter": lambda model,
    #     model_inputs,
    #     eval_fn: get_activation_dynamics_maxinput_weights(
    #         model, model_inputs, k_per_iteration=1, eval_fn=eval_fn, n_iterations=10
    #     ),
    #     "maxinput___10_per_iter___10_iter": lambda model,
    #     model_inputs,
    #     eval_fn: get_activation_dynamics_maxinput_weights(
    #         model, model_inputs, k_per_iteration=10, eval_fn=eval_fn, n_iterations=10
    #     ),
    #     "maxinput___100_per_iter___10_iter": lambda model,
    #     model_inputs,
    #     eval_fn: get_activation_dynamics_maxinput_weights(
    #         model, model_inputs, k_per_iteration=100, eval_fn=eval_fn, n_iterations=10
    #     ),
    #     "maxinput___1000_per_iter___10_iter": lambda model,
    #     model_inputs,
    #     eval_fn: get_activation_dynamics_maxinput_weights(
    #         model, model_inputs, k_per_iteration=1000, eval_fn=eval_fn, n_iterations=10
    #     ),
    #     "maxinput___2000_per_iter___10_iter": lambda model,
    #     model_inputs,
    #     eval_fn: get_activation_dynamics_maxinput_weights(
    #         model, model_inputs, k_per_iteration=2000, eval_fn=eval_fn, n_iterations=10
    #     ),
    #     "maxinput___4000_per_iter___10_iter": lambda model,
    #     model_inputs,
    #     eval_fn: get_activation_dynamics_maxinput_weights(
    #         model, model_inputs, k_per_iteration=4000, eval_fn=eval_fn, n_iterations=10
    #     ),
    #     "maxinput___8000_per_iter___10_iter": lambda model,
    #     model_inputs,
    #     eval_fn: get_activation_dynamics_maxinput_weights(
    #         model, model_inputs, k_per_iteration=8000, eval_fn=eval_fn, n_iterations=10
    #     ),
    #     #  'topk___1000_per_iter___10_iter': lambda model, model_inputs, eval_fn: get_activation_dynamics_topk_weights(model, model_inputs, k_per_iteration=1000, eval_fn=eval_fn, n_iterations=10),
    #     "massive___1_per_iter___10_iter": lambda model,
    #     model_inputs,
    #     eval_fn: get_activation_dynamics_massive_weights(
    #         model, model_inputs, k_per_iteration=1, eval_fn=eval_fn, n_iterations=10
    #     ),
    #     "massive___2_per_iter___10_iter": lambda model,
    #     model_inputs,
    #     eval_fn: get_activation_dynamics_massive_weights(
    #         model, model_inputs, k_per_iteration=2, eval_fn=eval_fn, n_iterations=10
    #     ),
    #     "massive___3_per_iter___10_iter": lambda model,
    #     model_inputs,
    #     eval_fn: get_activation_dynamics_massive_weights(
    #         model, model_inputs, k_per_iteration=3, eval_fn=eval_fn, n_iterations=10
    #     ),
    #     #  'massive___4_per_iter___10_iter': lambda model, model_inputs, eval_fn: get_activation_dynamics_massive_weights(model, model_inputs, k_per_iteration=4, eval_fn=eval_fn, n_iterations=10),
    # }

    for checkpoint in MODEL_LIST:
        for experiment_name, getinfo_fn in experiments.items():
            get_maxactivation_dynamics(checkpoint, getinfo_fn, experiment_name)
