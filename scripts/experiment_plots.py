#!/usr/bin/env python3
"""Generate the standard experiment plots."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from scripts.result_tables import (
    cached_source_paths,
    load_or_build_activation_result_table,
    load_or_build_gradient_result_table,
)

GRAD_ROOT = Path("results/grad_based/sparse_experiments")
DENSE_ROOT = Path("results/grad_based/dense_masks")
PLOT_ROOT = Path("results/plots")
ACT_ROOT = Path("results/act_based/exp_03_breaking_models")
DERIVED_ROOT = Path("assets/derived")
GRAD_CACHE = DERIVED_ROOT / "grad_based/sparse_experiments.csv.gz"
DENSE_CACHE = DERIVED_ROOT / "grad_based/dense_masks.csv.gz"
ACT_CACHE = DERIVED_ROOT / "act_based/exp_03_breaking_models.csv.gz"
SCORES = {
    "abs_w": "absw",
    "abs_grad_x_w": "abs",
    "neg_grad_x_w": "neg",
}
RANDOMIZED_SCORES = {
    score: SCORES[score] for score in ("abs_grad_x_w", "neg_grad_x_w")
}
# Endpoint scopes shown as full curves in the main paper. Intermediate block
# scopes remain summarized in tables rather than generated here.
LLM_CURVE_SCOPES = (
    ("mlp_down", "mlp_down"),
    ("all", "all"),
)


def run_plot_command(
    script: str,
    files: list[Path],
    args: list[str],
    *,
    pgf: bool,
    pdf: bool,
    use_cache: bool,
) -> None:
    cache_args = (
        ["--cache", str(GRAD_CACHE)]
        if script == "plot_removed_vs_eval.py"
        else ["--cache", str(ACT_CACHE)]
        if script == "plot_removed_vs_eval_actbased.py"
        else []
    ) if use_cache else ["--no-cache"]
    command = [
        sys.executable,
        "-m",
        f"scripts.{Path(script).stem}",
        *map(str, files),
        *args,
        *cache_args,
    ]
    if pgf:
        command.append("--add-pgf")
    if pdf:
        command.append("--add-pdf")
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def unique_result_files(paths: list[Path]) -> list[Path]:
    """Prefer .json.zst when both compressed and plain copies exist."""
    selected: dict[Path, Path] = {}
    for path in sorted(paths):
        key = path.with_suffix("") if path.name.endswith(".json.zst") else path
        previous = selected.get(key)
        if previous is None or path.name.endswith(".json.zst"):
            selected[key] = path
    return sorted(selected.values())


def grad_files() -> list[Path]:
    paths = unique_result_files(list(GRAD_ROOT.glob("*.json*")))
    if paths:
        return paths
    return [
        path for path in cached_source_paths(GRAD_CACHE) if path.parent == GRAD_ROOT
    ]


def random_files(factor: int) -> list[Path]:
    root = GRAD_ROOT / "random"
    paths = unique_result_files(list(root.glob(f"*random_x{factor}*")))
    if paths:
        return paths
    return [
        path
        for path in cached_source_paths(GRAD_CACHE)
        if path.parent == root and f"random_x{factor}" in path.name
    ]


def image_files() -> list[Path]:
    """Return only top-level ResNet and DeiT launch files."""
    paths = unique_result_files(
        [
            *GRAD_ROOT.glob("resnet-*.json*"),
            *GRAD_ROOT.glob("deit-*.json*"),
        ]
    )
    if paths:
        return paths
    return [
        path
        for path in cached_source_paths(GRAD_CACHE)
        if path.parent == GRAD_ROOT
        and path.name.startswith(("resnet-", "deit-"))
    ]


def random_image_files(factor: int) -> list[Path]:
    """Return only random-replay ResNet and DeiT launch files."""
    root = GRAD_ROOT / "random"
    paths = unique_result_files(
        [
            *root.glob(f"resnet-*random_x{factor}*"),
            *root.glob(f"deit-*random_x{factor}*"),
        ]
    )
    if paths:
        return paths
    return [
        path
        for path in cached_source_paths(GRAD_CACHE)
        if path.parent == root
        and path.name.startswith(("resnet-", "deit-"))
        and f"random_x{factor}" in path.name
    ]


def output(name: str) -> list[str]:
    return ["--output", str(PLOT_ROOT / name)]


def all_grad_files() -> list[Path]:
    return unique_result_files(
        [*GRAD_ROOT.rglob("*.json"), *GRAD_ROOT.rglob("*.json.zst")]
    )


def all_dense_files() -> list[Path]:
    if not DENSE_ROOT.is_dir():
        return []
    return unique_result_files(
        [*DENSE_ROOT.rglob("*.json"), *DENSE_ROOT.rglob("*.json.zst")]
    )


def all_act_files() -> list[Path]:
    if not ACT_ROOT.is_dir():
        return []
    return sorted(
        path
        for path in ACT_ROOT.iterdir()
        if path.is_file() and path.name.endswith((".lz4", ".msgpack"))
    )


def build_result_caches(*, rebuild: bool) -> None:
    gradient_paths = all_grad_files()
    if gradient_paths:
        load_or_build_gradient_result_table(
            gradient_paths, GRAD_CACHE, rebuild=rebuild
        )
        print(f"gradient result cache: {GRAD_CACHE}", flush=True)
    dense_paths = all_dense_files()
    if dense_paths:
        load_or_build_gradient_result_table(
            dense_paths, DENSE_CACHE, rebuild=rebuild
        )
        print(f"dense-mask result cache: {DENSE_CACHE}", flush=True)
    activation_paths = all_act_files()
    if activation_paths:
        load_or_build_activation_result_table(
            activation_paths, ACT_CACHE, rebuild=rebuild
        )
        print(f"activation result cache: {ACT_CACHE}", flush=True)


def generate_plots(
    *, pgf: bool, pdf: bool, rebuild_cache: bool, use_cache: bool
) -> None:
    if use_cache:
        build_result_caches(rebuild=rebuild_cache)

    def run_plot(
        script: str, files: list[Path], args: list[str], *, pgf: bool
    ) -> None:
        run_plot_command(
            script,
            files,
            args,
            pgf=pgf,
            pdf=pdf,
            use_cache=use_cache,
        )

    launches = grad_files()

    # Main-paper LLM curves: MLP-DOWN supports direct comparison with the
    # activation baselines; all parameters makes no layer-location assumption.
    for config_filter, filter_name in LLM_CURVE_SCOPES:
        for score, score_name in SCORES.items():
            common = [
                "--mode",
                "llm",
                "--filter",
                "type=llm",
                f"score={score}",
                f"filter={config_filter}",
            ]
            run_plot(
                "plot_removed_vs_eval.py",
                launches,
                common
                + output(
                    f"plot_grad_removed_weights_vs_eval_{filter_name}_{score_name}.png"
                ),
                pgf=pgf,
            )
            run_plot(
                "plot_removed_vs_eval.py",
                launches,
                common
                + ["--relative", "--activations", "--ylimit", "0", "2"]
                + output(
                    f"plot_grad_removed_weights_vs_act_{filter_name}_{score_name}.png"
                ),
                pgf=pgf,
            )

    # Random-replay LLM plots.
    for factor in (1, 2):
        for score, score_name in RANDOMIZED_SCORES.items():
            run_plot(
                "plot_removed_vs_eval.py",
                random_files(factor),
                [
                    "--mode",
                    "llm",
                    "--filter",
                    "type=llm",
                    f"score={score}",
                    "--group-by-seed",
                ]
                + output(
                    "plot_grad_removed_weights_vs_eval_"
                    f"all_{score_name}_rand_x{factor}.png"
                ),
                pgf=pgf,
            )

    # Use the same two endpoint scopes for LLM perplexity.
    for config_filter, filter_name in LLM_CURVE_SCOPES:
        for score, score_name in SCORES.items():
            run_plot(
                "plot_removed_vs_eval.py",
                launches,
                [
                    "--mode",
                    "llm",
                    "--filter",
                    "type=llm",
                    f"score={score}",
                    f"filter={config_filter}",
                    "--llm-metric",
                    "perplexity",
                    "--ylimit",
                    "1",
                    "1000",
                ]
                + output(
                    f"plot_grad_removed_weights_vs_ppl_{filter_name}_{score_name}.png"
                ),
                pgf=pgf,
            )

    # Random-replay LLM perplexity plots.
    for factor in (1, 2):
        for score, score_name in RANDOMIZED_SCORES.items():
            run_plot(
                "plot_removed_vs_eval.py",
                random_files(factor),
                [
                    "--mode",
                    "llm",
                    "--filter",
                    "type=llm",
                    f"score={score}",
                    "--llm-metric",
                    "perplexity",
                    "--group-by-seed",
                    "--ylimit",
                    "1",
                    "1000",
                ]
                + output(
                    "plot_grad_removed_weights_vs_ppl_"
                    f"all_{score_name}_rand_x{factor}.png"
                ),
                pgf=pgf,
            )

    # Activation-based results are all LLM launches and have no `type` field.
    act_files = sorted(ACT_ROOT.glob("*"))
    if not act_files:
        act_files = cached_source_paths(ACT_CACHE)
    for weights_fn in ("mwi", "swi"):
        act_filter = ["--filter", f"get_weights_fn={weights_fn}"]
        run_plot(
            "plot_removed_vs_eval_actbased.py",
            act_files,
            act_filter
            + output(f"plot_act_removed_weights_vs_eval_{weights_fn}.png"),
            pgf=pgf,
        )
        run_plot(
            "plot_removed_vs_eval_actbased.py",
            act_files,
            act_filter + ["--metric", "perplexity", "--ylimit", "1", "1000"]
            + output(f"plot_act_removed_weights_vs_ppl_{weights_fn}.png"),
            pgf=pgf,
        )
        # run_plot(
        #     "plot_removed_vs_eval_actbased.py",
        #     act_files,
        #     act_filter
        #     + ["--metric", "maxabs", "--relative", "--ylimit", "0", "2"]
        #     + output(f"plot_act_removed_weights_vs_maxabs_{weights_fn}.png"),
        #     pgf=pgf,
        # )

    # ResNet/ViT plots use eight calibration samples and the all-parameter scope.
    image_launches = image_files()
    for score, score_name in SCORES.items():
        image_filter = [
            f"score={score}",
            "filter=all",
            "datasets.calibration.n_samples=8",
        ]
        image_scale = ["--y-log-scale", "--ylimit", "0.0005", "1"]
        run_plot(
            "plot_removed_vs_eval.py",
            image_launches,
            ["--filter", *image_filter]
            + image_scale
            + output(
                f"plot_grad_removed_weights_vs_eval__img_all_{score_name}.png"
            ),
            pgf=pgf,
        )
        if score not in RANDOMIZED_SCORES:
            continue
        for factor in (1, 2):
            run_plot(
                "plot_removed_vs_eval.py",
                random_image_files(factor),
                ["--filter", *image_filter, "--group-by-seed"]
                + image_scale
                + output(
                    "plot_grad_removed_weights_vs_eval__img_"
                    f"all_{score_name}_rand_x{factor}.png"
                ),
                pgf=pgf,
            )



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pgf",
        action="store_true",
        default=os.environ.get("PGF") == "1",
        help="also generate PGF files (or set PGF=1)",
    )
    parser.add_argument(
        "--pdf",
        action="store_true",
        default=os.environ.get("PDF") == "1",
        help="also generate PDF files (or set PDF=1)",
    )
    parser.add_argument(
        "--rebuild-cache",
        action="store_true",
        help="reparse all source results before generating plots",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="parse raw result files without reading or writing derived caches",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.no_cache and args.rebuild_cache:
        raise ValueError("--rebuild-cache cannot be used with --no-cache")
    generate_plots(
        pgf=args.pgf,
        pdf=args.pdf,
        rebuild_cache=args.rebuild_cache,
        use_cache=not args.no_cache,
    )


if __name__ == "__main__":
    main()
