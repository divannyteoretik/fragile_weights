import argparse

from fragile_weights.config.dataset_configs import LLM_EVAL_ACC_TASKS


def add_llm_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--use-cache", action="store_true")

    parser.add_argument("--act-max-length", type=int, default=256)

    parser.add_argument("--calib-max-length", type=int, default=256)

    parser.add_argument("--eval-max-length", type=int, default=256)

    parser.add_argument("--accuracy-tasks", nargs="*", default=LLM_EVAL_ACC_TASKS)

    parser.add_argument(
        "--attn-implementation",
        default=None,
        help="Hugging Face attention implementation, e.g. eager or sdpa",
    )
