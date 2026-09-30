#!/usr/bin/env python3
"""Benchmark RNG and shuffling options for random mask index selection.

By default this samples a 1% removal set (10 million unique indices) from one
billion parameters, matching the dense-mask control workload.

Examples:
    python scripts/bench_random_choice.py
    python scripts/bench_random_choice.py --population 100000000 --trials 3
"""

from __future__ import annotations

import argparse
import gc
import platform
import statistics
import time
from collections.abc import Callable

import numpy as np

GeneratorFactory = Callable[[int], np.random.Generator]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--population", type=int, default=1_000_000_000)
    parser.add_argument("--removal-fraction", type=float, default=0.01)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.population <= 0 or args.trials <= 0:
        parser.error("population and trials must be positive")
    if not 0 <= args.removal_fraction <= 1:
        parser.error("removal-fraction must be between 0 and 1")

    sample_size = round(args.population * args.removal_fraction)
    cases: tuple[tuple[str, GeneratorFactory, bool], ...] = (
        ("default_rng", np.random.default_rng, True),
        ("default_rng/no-shuffle", np.random.default_rng, False),
        (
            "SFC64",
            lambda seed: np.random.Generator(np.random.SFC64(seed)),
            True,
        ),
        (
            "SFC64/no-shuffle",
            lambda seed: np.random.Generator(np.random.SFC64(seed)),
            False,
        ),
    )
    timings = {name: [] for name, _, _ in cases}
    checksum = 0

    for trial in range(args.trials):
        order = cases if trial % 2 == 0 else tuple(reversed(cases))
        for name, factory, shuffle in order:
            gc.collect()
            rng = factory(args.seed + trial)
            start = time.perf_counter()
            indices = rng.choice(
                args.population,
                size=sample_size,
                replace=False,
                shuffle=shuffle,
            )
            timings[name].append(time.perf_counter() - start)
            # Consume a few values so accidental benchmark changes cannot leave
            # the generated result entirely unused.
            if indices.size:
                checksum ^= int(indices[0]) ^ int(indices[-1])
            del indices, rng

    print(f"Python {platform.python_version()}, NumPy {np.__version__}")
    print(
        f"choice({args.population:,}, size={sample_size:,}, replace=False), "
        f"{args.trials} trials"
    )
    baseline = statistics.median(timings["default_rng"])
    for name, values in timings.items():
        median = statistics.median(values)
        rendered = ", ".join(f"{value:.4f}" for value in values)
        print(
            f"{name:<24} median={median:.4f}s "
            f"speedup={baseline / median:.3f}x trials=[{rendered}]"
        )
    print(f"Checksum: {checksum}")


if __name__ == "__main__":
    main()
