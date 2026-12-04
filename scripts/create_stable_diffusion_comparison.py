#!/usr/bin/env python3
"""Replay targeted and random Stable Diffusion removals and make an animation.

Example:

    uv run -m scripts.create_stable_diffusion_comparison \
        --launch-result-file results/grad_based/launch.json \
        --prompt "black cat on a white bench in a park" \
        --output assets/stable_diffusion_target_vs_random.webp

The targeted and randomized replays use the same prompt and image seed. The
random replay preserves the recorded number of removals per parameter tensor.
Intermediate replay results and PNG files are kept under the source result's
parent directory so video encoding can be repeated without rerunning inference.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch-result-file", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--negative-prompt")
    parser.add_argument("--image-seed", type=int, default=0)
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument("--device-map", choices=("auto", "cpu", "cuda", "mps"))
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--work-dir",
        type=Path,
        help="intermediate replay directory (default: beside launch result)",
    )
    parser.add_argument(
        "--rebuild-replays",
        action="store_true",
        help="delete and regenerate the intermediate replay directory",
    )
    parser.add_argument("--fps", type=float, default=4.0)
    parser.add_argument("--initial-hold", type=float, default=5.0)
    parser.add_argument("--final-hold", type=float, default=2.0)
    parser.add_argument("--removed-per-frame", type=int, default=1)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--font-size", type=int, default=36)
    parser.add_argument("--webp-quality", type=int, default=65)
    parser.add_argument("--webp-compression-level", type=int, default=6)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def image_dir_from_result(result_path: Path) -> Path:
    name = result_path.name
    for suffix in (".json.zst", ".json", ".zst"):
        if name.endswith(suffix):
            return result_path.with_name(name[: -len(suffix)])
    return result_path.with_suffix("")


def run(command: list[str]) -> None:
    print("+", subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def replay_command(
    args: argparse.Namespace,
    *,
    result_path: Path,
    randomize: bool,
) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "fragile_weights.grad_based.text_to_image.replay_images",
        "--launch-result-file",
        str(args.launch_result_file),
        "--prompt",
        args.prompt,
        "--image-seed",
        str(args.image_seed),
        "--out-file",
        str(result_path),
    ]
    if args.negative_prompt is not None:
        command.extend(["--negative-prompt", args.negative_prompt])
    if args.device_map is not None:
        command.extend(["--device-map", args.device_map])
    if args.dtype is not None:
        command.extend(["--dtype", args.dtype])
    if randomize:
        command.extend(
            [
                "--randomize",
                "--randomize-x-factor",
                "1",
                "--seed",
                str(args.random_seed),
            ]
        )
    return command


def ensure_replay(
    args: argparse.Namespace,
    *,
    result_path: Path,
    randomize: bool,
) -> Path:
    image_dir = image_dir_from_result(result_path)
    result_exists = result_path.is_file()
    images_exist = image_dir.is_dir() and (image_dir / "iteration_0000.png").is_file()
    if result_exists and images_exist:
        print(f"reusing replay: {result_path}")
        return image_dir
    if result_exists or image_dir.exists():
        raise FileExistsError(
            "incomplete replay output exists; remove it or use --rebuild-replays: "
            f"{result_path}, {image_dir}"
        )

    result_path.parent.mkdir(parents=True, exist_ok=True)
    run(replay_command(args, result_path=result_path, randomize=randomize))
    return image_dir


def video_command(
    args: argparse.Namespace,
    *,
    target_images: Path,
    random_images: Path,
) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "scripts.create_removal_video",
        str(target_images),
        str(args.output),
        "--random-image-dir",
        str(random_images),
        "--random-label",
        f"tensor-matched random",
        "--fps",
        str(args.fps),
        "--initial-hold",
        str(args.initial_hold),
        "--final-hold",
        str(args.final_hold),
        "--removed-per-frame",
        str(args.removed_per_frame),
        "--width",
        str(args.width),
        "--font-size",
        str(args.font_size),
        "--webp-quality",
        str(args.webp_quality),
        "--webp-compression-level",
        str(args.webp_compression_level),
    ]
    if args.overwrite:
        command.append("--overwrite")
    return command


def main() -> None:
    args = parse_args()
    source = args.launch_result_file.resolve()
    output = args.output.resolve()
    if output.suffix.lower() != ".webp":
        raise ValueError("--output must end with .webp")
    args.launch_result_file = source
    args.output = output
    work_dir = (
        args.work_dir.resolve()
        if args.work_dir is not None
        else source.parent / f"{output.stem}_video_replays"
    )
    if args.rebuild_replays and work_dir.exists():
        shutil.rmtree(work_dir)

    target_result = work_dir / "target.json"
    random_result = work_dir / f"random_seed_{args.random_seed}.json"
    target_images = ensure_replay(
        args,
        result_path=target_result,
        randomize=False,
    )
    random_images = ensure_replay(
        args,
        result_path=random_result,
        randomize=True,
    )
    run(
        video_command(
            args,
            target_images=target_images,
            random_images=random_images,
        )
    )


if __name__ == "__main__":
    main()
