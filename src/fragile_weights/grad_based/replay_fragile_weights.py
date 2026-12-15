"""Replay the removals in a sparse or dense launch result.

By default the recorded removals are reproduced exactly. Pass ``--randomize``
to replace them with same-tensor random removals, as in ``llm_chat.py``::

    python -m fragile_weights.grad_based.replay_fragile_weights \
        --launch-result-file results/run.json

    python -m fragile_weights.grad_based.replay_fragile_weights \
        --launch-result-file results/run.json --randomize \
        --randomize-x-factor 3 --seed 0

No gradients are recomputed. Both modes emit ``FragileWeightsLaunchResult``.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

from transformers import set_seed

from fragile_weights import project_relative_path
from fragile_weights.common import util
from fragile_weights.grad_based.base.grad_helpers import (
    MaskArtifact,
    WeightInfo,
    apply_sparse_removals,
    apply_sparse_removals_randomized,
    get_sparse_param_removal_info,
)
from fragile_weights.grad_based.base.model_adapter import ModelAdapter
from fragile_weights.grad_based.model_adapter_dict import MODEL_ADAPTER_DICT
from fragile_weights.grad_based.results import (
    FragileWeightsIterationResult,
    FragileWeightsLaunchResult,
)
from fragile_weights.grad_based.run_simple_fragile_weights import (
    FragileWeightsConfig,
    IterationFn,
    run_fragile_weight_iterations,
)


def replay_fragile_weights_iteration(
    adapter: ModelAdapter,
    iteration: int,
    experiment_config: FragileWeightsConfig,
    *,
    result_path: Path | None,
    launch_result: FragileWeightsLaunchResult,
    mode: Literal["sparse", "dense"],
    randomize: bool,
    x_factor: int,
    seed: int,
) -> FragileWeightsIterationResult:
    """Apply one recorded iteration, exactly or with randomized removals."""
    del experiment_config, result_path
    source_iteration_result = launch_result.history[iteration]

    sparse_removals: list[WeightInfo] | None = None
    dense_removals = None
    if mode == "dense":
        reference = source_iteration_result.dense_removed_params
        assert reference is not None and reference.directory is not None
        artifact = MaskArtifact.load(reference.directory)
        if randomize:
            removal_stats = artifact.randomized_apply(
                adapter.target_model,
                x_factor=x_factor,
                seed=seed + iteration - 1,
            )
        else:
            removal_stats = artifact.apply(adapter.target_model)
            dense_removals = reference
    else:
        source_removals = source_iteration_result.sparse_removed_params or []
        if randomize:
            sparse_removals = []
            apply_sparse_removals_randomized(
                adapter.target_model,
                source_removals,
                x_factor,
                removed_weights=sparse_removals,
                seed=seed + iteration - 1,
            )
        else:
            sparse_removals = source_removals
            apply_sparse_removals(
                adapter.target_model,
                sparse_removals,
            )
        removal_stats = get_sparse_param_removal_info(sparse_removals)

    ppl_llama_only = bool(launch_result.config.get("ppl_llama_only", False))
    return FragileWeightsIterationResult(
        iteration=iteration,
        sparse_removed_params=sparse_removals,
        dense_removed_params=dense_removals,
        rm_param_stats=removal_stats,
        eval_result=adapter.evaluate(),
        act_collector=(
            source_iteration_result.act_collector
            if ppl_llama_only
            else adapter.collect_topk_act()
        ),
    )


def replay_result(
    adapter: ModelAdapter,
    source: FragileWeightsLaunchResult,
    *,
    result_path: Path | None = None,
    randomize: bool = False,
    x_factor: int = 1,
    seed: int = 0,
    iteration_fn: IterationFn = replay_fragile_weights_iteration,
    **iteration_kwargs: Any,
) -> FragileWeightsLaunchResult:
    """Replay a launch, incrementally saving it when a result path is given."""
    if x_factor < 1:
        raise ValueError("x_factor must be at least 1")
    if not randomize and x_factor != 1:
        raise ValueError("x_factor requires randomize=True")

    mode = source.validate_for_replay()
    config = dict(source.config)
    config["seed"] = seed
    config["replay"] = {
        "randomize": randomize,
        "x_factor": x_factor,
        "seed": seed,
    }
    if randomize:
        if mode == "dense":
            config["dense_fraction_per_iter"] = (
                config.get("dense_fraction_per_iter", 0) * x_factor
            )
            config["save_mask_artifact"] = False
        else:
            config["sparse_k_per_iter"] = config.get("sparse_k_per_iter", 0) * x_factor

    config["iterations"] = len(source.history) - 1
    if mode == "dense":
        config["sparse_k_per_iter"] = 0
    experiment_config = replace(
        FragileWeightsConfig.from_config(config),
        seed=seed,
        iterations=len(source.history) - 1,
    )

    return run_fragile_weight_iterations(
        adapter,
        experiment_config,
        iteration_fn,
        launch_config=config,
        result_path=result_path,
        launch_result=source,
        mode=mode,
        randomize=randomize,
        x_factor=x_factor,
        seed=seed,
        collect_baseline_activations=not bool(config.get("ppl_llama_only", False)),
        **iteration_kwargs,
    )


def default_replay_output_path(source: Path, replay_suffix: str) -> Path:
    """Place a replay beside its source while preserving JSON compression."""
    for file_suffix in (".json.zst", ".json"):
        if source.name.endswith(file_suffix):
            basename = source.name.removesuffix(file_suffix)
            return source.with_name(f"{basename}__{replay_suffix}{file_suffix}")
    return source.with_name(f"{source.stem}__{replay_suffix}.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch-result-file", type=Path, required=True)
    parser.add_argument("--randomize", action="store_true")
    parser.add_argument("--randomize-x-factor", "--x-factor", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-file", type=Path)
    parser.add_argument("--device-map", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"])
    parser.add_argument(
        "--ppl-llama-only",
        action="store_true",
        help="compute only ppl_llama; skip legacy PPL and accuracy",
    )
    args = parser.parse_args()
    if args.randomize_x_factor < 1:
        parser.error("--randomize-x-factor must be at least 1")
    if not args.randomize and args.randomize_x_factor != 1:
        parser.error("--randomize-x-factor requires --randomize")

    source_path = args.launch_result_file
    if args.randomize:
        suffix = f"random_x{args.randomize_x_factor}__seed_{args.seed}"
    else:
        suffix = "replay"
    output_path = args.out_file or default_replay_output_path(source_path, suffix)
    if output_path.resolve() == source_path.resolve():
        parser.error("output must not overwrite the source result")
    if output_path.exists():
        parser.error(f"output already exists: {output_path}")

    source = FragileWeightsLaunchResult.load(source_path)
    source.validate_for_replay()
    load_config = dict(source.config)
    for key in ("device_map", "dtype"):
        value = getattr(args, key)
        if value is not None:
            load_config[key] = value
    if args.ppl_llama_only:
        load_config["ppl_metrics"] = ("ppl_llama",)
        load_config["accuracy_tasks"] = ()
        load_config["ppl_llama_only"] = True
        datasets = dict(load_config.get("datasets", {}))
        datasets["activations"] = None
        load_config["datasets"] = datasets
    # CLI runs use 'mode'; grid runs use 'type'; older runs are LLMs.
    adapter_type = load_config.get("mode", load_config.get("type", "llm"))
    if adapter_type not in MODEL_ADAPTER_DICT:
        parser.error(f"unknown model adapter type: {adapter_type!r}")

    set_seed(args.seed)
    adapter = MODEL_ADAPTER_DICT[adapter_type].from_config(load_config)
    result = replay_result(
        adapter,
        source.model_copy(update={"config": load_config}),
        result_path=output_path,
        randomize=args.randomize,
        x_factor=args.randomize_x_factor,
        seed=args.seed,
    )
    result.config["replay"]["source_result"] = project_relative_path(source_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    util.write_json(result.model_dump(mode="json"), output_path)
    util.log.info("saved replay result: %s", output_path)


if __name__ == "__main__":
    main()
