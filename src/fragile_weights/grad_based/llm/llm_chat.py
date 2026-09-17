import argparse
import json

import torch
from transformers import (
    AutoTokenizer,
    BatchEncoding,
    PreTrainedTokenizerBase,
    set_seed,
)

from fragile_weights.common import llm_util
from fragile_weights.grad_based.base.grad_helpers import (
    apply_sparse_removals,
    apply_sparse_removals_randomized,
)
from fragile_weights.grad_based.results import FragileWeightsLaunchResult


# removal command is "rm [n_iterations]"
# where [n_iteration] is an optional integer
def n_removal_iterations_from_input(some_input: str) -> int | None:
    split_inp = some_input.split()
    if not split_inp or split_inp[0] != "rm":
        return None
    if len(split_inp) > 1:
        try:
            return int(split_inp[1])
        except ValueError:
            return None
    # that was "rm" without a number => going through one removal iteration
    return 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--launch-result-file", required=True)
    parser.add_argument(
        "--max-new-tokens",
        "--max-length",
        dest="max_new_tokens",
        type=int,
        default=256,
    )
    parser.add_argument("--randomize", action="store_true")
    parser.add_argument("--randomize-x-factor", type=int, default=1)
    parser.add_argument(
        "--device-map", choices=["cuda", "auto", "cpu", "mps"], default="auto"
    )
    parser.add_argument(
        "--dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16"
    )
    parser.add_argument("--disable-cache", action="store_true")
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed for randomized weight removal and generation sampling.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Temperature for generation sampling",
    )
    parser.add_argument(
        "--sampling-stats",
        action="store_true",
        help="Print the candidate count and selected-token probability at each step.",
    )

    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be at least 1")
    if args.randomize_x_factor < 1:
        parser.error("--randomize-x-factor must be at least 1")
    if args.temperature < 0:
        parser.error("--temperature cannot be negative")

    set_seed(args.seed)

    with open(args.launch_result_file, "r") as f:
        serialized_launch_result = json.load(f)
    if not isinstance(serialized_launch_result, dict):
        raise TypeError("launch result must be a JSON object")
    launch_result = FragileWeightsLaunchResult.model_validate(serialized_launch_result)
    if launch_result.config.get("dense_fraction_per_iter", 0) > 0:
        raise ValueError(
            "dense-mask launch results are not supported: their masks are stored "
            "separately and cannot be reconstructed as sparse removals"
        )

    load_config = dict(launch_result.config)
    load_config.update(
        dtype=args.dtype,
        device_map=args.device_map,
        use_cache=not args.disable_cache,
    )
    model = llm_util.load_model(load_config)
    model.eval()

    model_path = load_config["model"]
    loaded_tokenizer = AutoTokenizer.from_pretrained(model_path)
    if loaded_tokenizer is None:
        raise RuntimeError(f"failed to load tokenizer from {model_path}")
    if not isinstance(loaded_tokenizer, PreTrainedTokenizerBase):
        raise TypeError(
            f"unsupported tokenizer type: {type(loaded_tokenizer).__name__}"
        )
    tokenizer = loaded_tokenizer
    llm_util.ensure_pad_token(tokenizer)

    device = llm_util.get_llm_input_device(model)
    current_iteration = 0
    counts = {}

    def get_n_removed():
        return sum(counts.values())

    while True:
        cur_iter_info = launch_result.history[current_iteration]
        ppl = (
            cur_iter_info.eval_result.get("ppl")
            if cur_iter_info.eval_result is not None
            else None
        )
        n_removed = get_n_removed()

        print("=" * 100)
        ppl_label = (
            "reference selected-weight ppl"
            if args.randomize and current_iteration > 0
            else "ppl"
        )
        print(f"n removed weights: {n_removed}  {ppl_label}: {ppl}")
        print("=" * 100)
        inp = input("Enter a message or type 'rm' to remove weights\n\n>")
        print("-" * 100 + "\n")
        if not inp:
            continue
        if inp == "exit":
            break

        n_removal_iters = n_removal_iterations_from_input(inp)
        if n_removal_iters is not None:
            for _ in range(n_removal_iters):
                if current_iteration + 1 >= len(launch_result.history):
                    print("No more removal iterations are available.\n")
                    break
                current_iteration += 1
                selected_weights = launch_result.history[
                    current_iteration
                ].sparse_removed_params
                if not selected_weights:
                    raise ValueError(
                        f"iteration {current_iteration} has no sparse removed "
                        "parameters"
                    )

                if args.randomize:
                    new_counts = apply_sparse_removals_randomized(
                        model,
                        selected_weights,
                        args.randomize_x_factor,
                    )
                else:
                    new_counts = apply_sparse_removals(model, selected_weights)

                for k in new_counts:
                    counts[k] = counts.get(k, 0) + new_counts[k]
            continue

        messages = [{"role": "user", "content": inp}]
        if tokenizer.chat_template:
            encoded = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
            )
            if not isinstance(encoded, BatchEncoding):
                raise TypeError(
                    "apply_chat_template did not return a BatchEncoding despite "
                    "return_dict=True"
                )
        else:
            encoded = tokenizer(inp, return_tensors="pt")

        model_inputs = encoded.to(device)
        input_ids = model_inputs["input_ids"]
        if not isinstance(input_ids, torch.Tensor):
            raise TypeError("tokenizer input_ids must be a PyTorch tensor")
        attention_mask = model_inputs.get("attention_mask")
        if attention_mask is not None and not isinstance(attention_mask, torch.Tensor):
            raise TypeError("tokenizer attention_mask must be a PyTorch tensor")

        if args.temperature > 0:
            do_sample = True
            temperature = args.temperature
        else:
            do_sample = False
            temperature = None

        with torch.inference_mode():
            response = model.generate(  # ty: ignore
                inputs=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=args.max_new_tokens,
                do_sample=do_sample,
                temperature=temperature,
                use_cache=not args.disable_cache,
                pad_token_id=tokenizer.pad_token_id,
                return_dict_in_generate=args.sampling_stats,
                output_scores=args.sampling_stats,
            )

        if args.sampling_stats:
            if isinstance(response, torch.Tensor):
                raise TypeError("generation did not return sampling statistics")
            sequences = response.sequences
            generation_scores = response.scores
            if generation_scores is None:
                raise TypeError("generation did not return per-token scores")
        else:
            if not isinstance(response, torch.Tensor):
                raise TypeError("generation unexpectedly returned a structured result")
            sequences = response
            generation_scores = None

        prompt_length = input_ids.shape[-1]
        generated = sequences[0, prompt_length:]
        print(tokenizer.decode(generated, skip_special_tokens=True))

        if generation_scores is not None:
            print("\nSampling stats:")
            for step, (scores, selected_id) in enumerate(
                zip(generation_scores, generated, strict=True), 1
            ):
                processed_logits = scores[0]
                actual_k = int(torch.isfinite(processed_logits).sum().item())
                probabilities = torch.softmax(processed_logits.float(), dim=-1)
                token_id = int(selected_id.item())
                selected_probability = float(probabilities[token_id].item())
                token = tokenizer.decode([token_id])
                print(
                    f"  step={step} token={token!r} actual_k={actual_k} "
                    f"probability={selected_probability:.6f}"
                )


if __name__ == "__main__":
    main()
