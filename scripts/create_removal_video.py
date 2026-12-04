#!/usr/bin/env python3
"""Create an annotated animation from Stable Diffusion replay images.

Examples:

    python3 -m scripts.create_removal_video \
        results/replay_images \
        assets/stable_diffusion_removals.webp

    python3 -m scripts.create_removal_video \
        results/target_images \
        assets/stable_diffusion_comparison.webp \
        --random-image-dir results/random_images

Pillow performs all resizing, panel composition, annotation, and animated-WebP
encoding.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, features

ITERATION_RE = re.compile(r"iteration_(\d+)\.png$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image_dir", type=Path, help="targeted replay image directory")
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--random-image-dir",
        type=Path,
        help="optional tensor-matched random replay image directory",
    )
    parser.add_argument(
        "--target-label",
        default="targeted",
        help="label for the left comparison panel (default: targeted)",
    )
    parser.add_argument(
        "--random-label",
        default="tensor-matched random",
        help="label for the right comparison panel",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=4.0,
        help="frame rate after the baseline frame (default: 4)",
    )
    parser.add_argument(
        "--initial-hold",
        type=float,
        default=5.0,
        help="seconds to display the baseline frame (default: 5)",
    )
    parser.add_argument(
        "--final-hold",
        type=float,
        default=2.0,
        help="additional seconds to hold the final frame (default: 2)",
    )
    parser.add_argument(
        "--removed-per-frame",
        type=int,
        default=1,
        help="parameters removed between consecutive images (default: 1)",
    )
    parser.add_argument(
        "--width",
        type=int,
        help="total output width (default: 720 single-panel, 1280 comparison)",
    )
    parser.add_argument(
        "--font-size",
        type=int,
        default=36,
        help="label font size (default: 36)",
    )
    parser.add_argument(
        "--font",
        type=Path,
        help="optional TrueType/OpenType font path",
    )
    parser.add_argument(
        "--webp-quality",
        type=int,
        default=65,
        help="animated WebP quality from 0 to 100 (default: 65)",
    )
    parser.add_argument(
        "--webp-compression-level",
        type=int,
        default=6,
        help="animated WebP compression effort from 0 to 6 (default: 6)",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate inputs and print the render plan without writing output",
    )
    return parser.parse_args()


def iteration_images(image_dir: Path) -> list[Path]:
    images: list[tuple[int, Path]] = []
    for path in image_dir.glob("iteration_*.png"):
        match = ITERATION_RE.fullmatch(path.name)
        if match:
            images.append((int(match.group(1)), path))
    images.sort()
    if not images:
        raise FileNotFoundError(f"no iteration_XXXX.png images found in {image_dir}")

    iterations = [iteration for iteration, _ in images]
    expected = list(range(iterations[-1] + 1))
    if iterations != expected:
        missing = sorted(set(expected) - set(iterations))
        raise ValueError(
            "images must form a contiguous sequence beginning at iteration 0; "
            f"missing iterations: {missing}"
        )
    return [path for _, path in images]


def load_font(path: Path | None, size: int) -> ImageFont.ImageFont:
    if path is not None:
        return ImageFont.truetype(str(path), size)

    candidates = (
        "DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
    )
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def resize_to_width(image: Image.Image, width: int) -> Image.Image:
    height = round(image.height * width / image.width)
    return image.resize((width, height), Image.Resampling.LANCZOS)


def draw_label(
    image: Image.Image,
    text: str,
    *,
    font: ImageFont.ImageFont,
    position: str,
) -> None:
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    text_width = right - left
    text_height = bottom - top
    padding_x = 12
    padding_y = 8
    margin = 20

    if position == "top-right":
        box_right = image.width - margin
        box_left = box_right - text_width - 2 * padding_x
        box_top = margin
        box_bottom = box_top + text_height + 2 * padding_y
    elif position == "bottom-left":
        box_left = margin
        box_right = box_left + text_width + 2 * padding_x
        box_bottom = image.height - margin
        box_top = box_bottom - text_height - 2 * padding_y
    else:
        raise ValueError(f"unknown label position: {position}")

    draw.rounded_rectangle(
        (box_left, box_top, box_right, box_bottom),
        radius=6,
        fill=(0, 0, 0, 170),
    )
    draw.text(
        (box_left + padding_x - left, box_top + padding_y - top),
        text,
        font=font,
        fill=(255, 255, 255, 255),
    )
    image.alpha_composite(overlay)


def render_frame(
    target_path: Path,
    random_path: Path | None,
    *,
    iteration: int,
    width: int,
    removed_per_frame: int,
    target_label: str,
    random_label: str,
    font: ImageFont.ImageFont,
) -> Image.Image:
    comparison = random_path is not None
    panel_width = width // 2 if comparison else width

    with Image.open(target_path) as source:
        target = resize_to_width(source.convert("RGBA"), panel_width)
    if comparison:
        assert random_path is not None
        with Image.open(random_path) as source:
            random = resize_to_width(source.convert("RGBA"), panel_width)
        if target.height != random.height:
            raise ValueError(
                "target and random images have different aspect ratios: "
                f"{target_path}, {random_path}"
            )
        draw_label(target, target_label, font=font, position="bottom-left")
        draw_label(random, random_label, font=font, position="bottom-left")
        frame = Image.new("RGBA", (width, target.height))
        frame.paste(target, (0, 0))
        frame.paste(random, (panel_width, 0))
    else:
        frame = target

    removal_label = (
        "no removals"
        if iteration == 0
        else f"{iteration * removed_per_frame} removed"
    )
    draw_label(frame, removal_label, font=font, position="top-right")
    return frame.convert("RGB")


def render_frames(
    target_paths: list[Path],
    random_paths: list[Path] | None,
    args: argparse.Namespace,
) -> list[Image.Image]:
    font = load_font(args.font, args.font_size)
    frames = []
    for iteration, target_path in enumerate(target_paths):
        random_path = random_paths[iteration] if random_paths is not None else None
        frames.append(
            render_frame(
                target_path,
                random_path,
                iteration=iteration,
                width=args.width,
                removed_per_frame=args.removed_per_frame,
                target_label=args.target_label,
                random_label=args.random_label,
                font=font,
            )
        )
    return frames


def save_webp(frames: list[Image.Image], args: argparse.Namespace) -> None:
    if not features.check("webp"):
        raise RuntimeError("this Pillow build does not support WebP")
    frame_duration = round(1000 / args.fps)
    durations = [frame_duration] * len(frames)
    durations[0] = round(args.initial_hold * 1000)
    durations[-1] += round(args.final_hold * 1000)
    frames[0].save(
        args.output,
        format="WEBP",
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        lossless=False,
        quality=args.webp_quality,
        method=args.webp_compression_level,
    )


def main() -> None:
    args = parse_args()
    if args.fps <= 0:
        raise ValueError("--fps must be positive")
    if args.initial_hold <= 0:
        raise ValueError("--initial-hold must be positive")
    if args.final_hold < 0:
        raise ValueError("--final-hold cannot be negative")
    if args.removed_per_frame <= 0:
        raise ValueError("--removed-per-frame must be positive")
    if args.font_size <= 0:
        raise ValueError("--font-size must be positive")
    if not 0 <= args.webp_quality <= 100:
        raise ValueError("--webp-quality must be between 0 and 100")
    if not 0 <= args.webp_compression_level <= 6:
        raise ValueError("--webp-compression-level must be between 0 and 6")

    if args.output.suffix.lower() != ".webp":
        raise ValueError("output filename must end with .webp")

    target_paths = iteration_images(args.image_dir)
    random_paths: list[Path] | None = None
    if args.random_image_dir is not None:
        random_paths = iteration_images(args.random_image_dir)
        if len(target_paths) != len(random_paths):
            raise ValueError(
                "target and random image directories must contain the same "
                f"number of frames: {len(target_paths)} != {len(random_paths)}"
            )

    comparison = random_paths is not None
    if args.width is None:
        args.width = 1280 if comparison else 720
    if args.width <= 0 or args.width % (4 if comparison else 2):
        requirement = "divisible by 4" if comparison else "even"
        raise ValueError(f"--width must be positive and {requirement}")
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"output already exists: {args.output}")

    print(
        f"rendering {len(target_paths)} "
        f"{'comparison' if comparison else 'target'} frames at {args.width}px"
    )
    if args.dry_run:
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    frames = render_frames(target_paths, random_paths, args)
    save_webp(frames, args)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
