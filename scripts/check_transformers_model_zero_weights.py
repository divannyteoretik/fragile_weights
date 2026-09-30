#!/usr/bin/env python3
"""Load a Transformers model and report parameters containing exact zeroes.

Examples:
    python scripts/check_transformers_model_zero_weights.py gpt2
    python scripts/check_transformers_model_zero_weights.py google-bert/bert-base-uncased
    python scripts/check_transformers_model_zero_weights.py MODEL_ID --trust-remote-code

This supports model repositories loadable by ``transformers.AutoModel``. It does
not cover models requiring another library, such as Diffusers pipelines.
"""

from __future__ import annotations

import argparse

import torch
from transformers import AutoModel

import dotenv

dotenv.load_dotenv()


def count_zeroes(parameter: torch.Tensor, chunk_elements: int) -> int:
    """Count exact zeroes while bounding the temporary comparison tensor."""
    flat = parameter.detach().reshape(-1)
    count = 0
    for start in range(0, flat.numel(), chunk_elements):
        chunk = flat[start : start + chunk_elements]
        count += int((chunk == 0).sum().item())
    return count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_id", help="local path or Hugging Face model ID")
    parser.add_argument("--revision", default="main")
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="allow model-defined Python code from the repository",
    )
    parser.add_argument(
        "--chunk-elements",
        type=int,
        default=4_000_000,
        help="maximum elements compared at once (default: %(default)s)",
    )
    args = parser.parse_args()
    if args.chunk_elements <= 0:
        parser.error("--chunk-elements must be positive")
    return args


def main() -> None:
    args = parse_args()
    print(f"Loading {args.model_id} ...")
    model = AutoModel.from_pretrained(
        args.model_id,
        revision=args.revision,
        trust_remote_code=args.trust_remote_code,
        dtype="auto",
        low_cpu_mem_usage=True,
    )

    parameter_count = 0
    parameters_with_zeroes = 0
    element_count = 0
    zero_count = 0

    with torch.inference_mode():
        for name, parameter in model.named_parameters():
            numel = parameter.numel()
            zeroes = count_zeroes(parameter, args.chunk_elements)
            parameter_count += 1
            element_count += numel
            zero_count += zeroes
            if zeroes:
                parameters_with_zeroes += 1
                print(
                    f"ZEROES  {name}  {zeroes:,}/{numel:,} "
                    f"({zeroes / max(numel, 1):.6%})"
                )

    print(
        f"Summary: {parameters_with_zeroes:,}/{parameter_count:,} parameters "
        f"contain zeroes; {zero_count:,}/{element_count:,} parameter elements "
        f"are zero ({zero_count / max(element_count, 1):.6%})."
    )


if __name__ == "__main__":
    main()
