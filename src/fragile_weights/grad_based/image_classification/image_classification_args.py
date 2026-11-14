import argparse


def add_mnistmlp_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset", default="ylecun/mnist")
    parser.add_argument("--dataset-name", default=None)
    parser.add_argument("--dataset-split", default="train")
    parser.add_argument("--image-column", default="image")
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--negative-slope", type=float, default=0.0)


def add_huggingface_image_classification_args(
    parser: argparse.ArgumentParser,
) -> None:
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--dataset-name", default=None)
    parser.add_argument("--dataset-split", default="validation")
    parser.add_argument("--image-column", default="image")
    parser.add_argument("--label-column", default="label")
