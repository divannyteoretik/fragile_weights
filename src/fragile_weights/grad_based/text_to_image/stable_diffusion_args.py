"""CLI arguments for Stable Diffusion fragile-weight experiments."""

import argparse


def add_stable_diffusion_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset", default="reach-vb/pokemon-blip-captions")
    parser.add_argument("--dataset-name", default=None)
    parser.add_argument("--dataset-split", default="train")
    parser.add_argument("--image-column", default="image")
    parser.add_argument("--caption-column", default="text")
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
