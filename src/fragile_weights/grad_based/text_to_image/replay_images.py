"""Replay a Stable Diffusion removal result and render every iteration.

Example::

    python -m fragile_weights.grad_based.text_to_image.replay_images \
        --launch-result-file results/grad_based/run.json \
        --prompt "a photograph of an astronaut riding a horse" \
        --device-map mps --dtype float16

The same prompt and image seed are used for the baseline and every removal
iteration, making visual differences attributable to the weight removals.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from fragile_weights import project_relative_path
from fragile_weights.common import util
from fragile_weights.grad_based.base.model_adapter import ModelAdapter
from fragile_weights.grad_based.replay_fragile_weights import (
    replay_fragile_weights_iteration,
    replay_result,
)
from fragile_weights.grad_based.results import (
    FragileWeightsIterationResult,
    FragileWeightsLaunchResult,
)
from fragile_weights.grad_based.run_simple_fragile_weights import FragileWeightsConfig
from fragile_weights.grad_based.text_to_image.stable_diffusion_adapter import (
    StableDiffusionModelAdapter,
)


def generate_and_save(
    adapter: StableDiffusionModelAdapter,
    *,
    prompt: str,
    negative_prompt: str | None,
    guidance_scale: float,
    inference_steps: int,
    image_seed: int,
    image_dir: Path,
    iteration: int,
) -> Path:
    """Generate and save the image for one model state."""
    image = adapter.generate_image(
        prompt,
        seed=image_seed,
        negative_prompt=negative_prompt,
        guidance_scale=guidance_scale,
        inference_steps=inference_steps,
    )
    path = image_dir / f"iteration_{iteration:04d}.png"
    image.save(path)
    util.log.info("saved iteration %d image: %s", iteration, path)
    return path


def replay_and_generate_image_iteration(
    adapter: ModelAdapter,
    iteration: int,
    experiment_config: FragileWeightsConfig,
    *,
    prompt: str,
    negative_prompt: str | None,
    guidance_scale: float,
    inference_steps: int,
    image_seed: int,
    image_dir: Path,
    **kwargs: Any,
) -> FragileWeightsIterationResult:
    """Replay one removal iteration and render its resulting model state."""
    if not isinstance(adapter, StableDiffusionModelAdapter):
        raise TypeError("image replay requires StableDiffusionModelAdapter")
    result = replay_fragile_weights_iteration(
        adapter,
        iteration,
        experiment_config,
        **kwargs,
    )
    generate_and_save(
        adapter,
        prompt=prompt,
        negative_prompt=negative_prompt,
        guidance_scale=guidance_scale,
        inference_steps=inference_steps,
        image_seed=image_seed,
        image_dir=image_dir,
        iteration=iteration,
    )
    return result


def _default_paths(
    source_path: Path,
    *,
    randomize: bool,
    x_factor: int,
    seed: int,
) -> tuple[Path, Path]:
    suffix = f"random_x{x_factor}__seed_{seed}" if randomize else "replay"
    stem = f"{source_path.stem}__{suffix}__images"
    return source_path.with_name(f"{stem}.json"), source_path.with_name(stem)


def _image_dir_from_result_path(result_path: Path) -> Path:
    """Derive the image directory from the serialized replay result path."""
    name = result_path.name
    for suffix in (".json.zst", ".json", ".zst"):
        if name.endswith(suffix):
            return result_path.with_name(name[: -len(suffix)])
    return result_path.with_suffix("")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch-result-file", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--negative-prompt")
    parser.add_argument("--guidance-scale", type=float, default=7.5)
    parser.add_argument("--inference-steps", type=int, default=20)
    parser.add_argument("--image-seed", type=int, default=0)
    parser.add_argument("--randomize", action="store_true")
    parser.add_argument("--randomize-x-factor", "--x-factor", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0, help="Removal RNG seed")
    parser.add_argument(
        "--image-dir",
        type=Path,
        help="image output directory (default: derived from --out-file)",
    )
    parser.add_argument("--out-file", type=Path)
    parser.add_argument("--device-map", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"])
    args = parser.parse_args()

    if args.randomize_x_factor < 1:
        parser.error("--randomize-x-factor must be at least 1")
    if not args.randomize and args.randomize_x_factor != 1:
        parser.error("--randomize-x-factor requires --randomize")

    source_path = args.launch_result_file
    default_result_path, _ = _default_paths(
        source_path,
        randomize=args.randomize,
        x_factor=args.randomize_x_factor,
        seed=args.seed,
    )
    result_path = args.out_file or default_result_path
    image_dir = args.image_dir or _image_dir_from_result_path(result_path)
    if result_path.resolve() == source_path.resolve():
        parser.error("output must not overwrite the source result")
    if result_path.exists():
        parser.error(f"output already exists: {result_path}")

    source = FragileWeightsLaunchResult.load(source_path)
    source.validate_for_replay()
    load_config = dict(source.config)
    adapter_type = load_config.get("mode", load_config.get("type"))
    if adapter_type != "stable-diffusion":
        parser.error(
            f"source result must use mode/type 'stable-diffusion', got {adapter_type!r}"
        )
    for key in ("device_map", "dtype"):
        value = getattr(args, key)
        if value is not None:
            load_config[key] = value

    expected_images = [
        image_dir / f"iteration_{iteration:04d}.png"
        for iteration in range(len(source.history))
    ]
    existing_images = [path for path in expected_images if path.exists()]
    if existing_images:
        parser.error(f"image output already exists: {existing_images[0]}")
    image_dir.mkdir(parents=True, exist_ok=True)
    result_path.parent.mkdir(parents=True, exist_ok=True)

    # This visual demo only applies recorded removals and runs inference. It
    # intentionally avoids loading the calibration/evaluation dataset.
    adapter = StableDiffusionModelAdapter.from_config(load_config, load_dataset=False)

    generate_and_save(
        adapter,
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        guidance_scale=args.guidance_scale,
        inference_steps=args.inference_steps,
        image_seed=args.image_seed,
        image_dir=image_dir,
        iteration=0,
    )
    result = replay_result(
        adapter,
        source.model_copy(update={"config": load_config}),
        result_path=result_path,
        randomize=args.randomize,
        x_factor=args.randomize_x_factor,
        seed=args.seed,
        iteration_fn=replay_and_generate_image_iteration,
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        guidance_scale=args.guidance_scale,
        inference_steps=args.inference_steps,
        image_seed=args.image_seed,
        image_dir=image_dir,
    )
    result.config["replay"]["source_result"] = project_relative_path(source_path)
    result.config["image_demo"] = {
        "prompt": args.prompt,
        "negative_prompt": args.negative_prompt,
        "image_seed": args.image_seed,
        "image_dir": project_relative_path(image_dir),
        "guidance_scale": args.guidance_scale,
        "inference_steps": args.inference_steps,
    }
    util.write_json(result.model_dump(mode="json"), result_path)
    util.log.info("saved image replay result: %s", result_path)


if __name__ == "__main__":
    main()
