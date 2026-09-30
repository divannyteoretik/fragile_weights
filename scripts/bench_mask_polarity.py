#!/usr/bin/env python3
"""Benchmark keep-mask versus remove-mask construction and application.

The benchmark uses NumPy as a CPU proxy for the boolean indexing done by
``MaskTensorRecord.apply``. To keep peak memory bounded, it repeatedly applies a
large chunk until ``--params`` total elements have been processed.

Examples:
    python scripts/bench_mask_polarity.py
    python scripts/bench_mask_polarity.py --params 100000000 --chunk-size 10000000
"""

from __future__ import annotations

import argparse
import gc
import platform
import statistics
import time
from collections.abc import Callable

import numpy as np


def make_remove_mask(
    size: int, removal_fraction: float, seed: int
) -> np.ndarray:
    n_removed = round(size * removal_fraction)
    mask = np.zeros(size, dtype=np.bool_)
    rng = np.random.default_rng(seed)
    indices = rng.choice(size, size=n_removed, replace=False, shuffle=False)
    mask[indices] = True
    return mask


def time_call(fn: Callable[[], None]) -> float:
    gc.collect()
    start = time.perf_counter()
    fn()
    return time.perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", type=int, default=1_000_000_000)
    parser.add_argument("--chunk-size", type=int, default=4_000_000)
    parser.add_argument("--removal-fraction", type=float, default=0.01)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.params <= 0 or args.chunk_size <= 0 or args.trials <= 0:
        parser.error("params, chunk-size, and trials must be positive")
    if args.params % args.chunk_size:
        parser.error("params must be evenly divisible by chunk-size")
    if not 0 <= args.removal_fraction <= 1:
        parser.error("removal-fraction must be between 0 and 1")

    loops = args.params // args.chunk_size
    remove_mask = make_remove_mask(
        args.chunk_size, args.removal_fraction, args.seed
    )
    keep_mask = ~remove_mask
    parameter = np.ones(args.chunk_size, dtype=np.float16)

    def old_apply() -> None:
        for _ in range(loops):
            drop = ~keep_mask
            parameter[drop] = 0

    def new_apply() -> None:
        for _ in range(loops):
            parameter[remove_mask] = 0

    def old_build_and_apply() -> None:
        for _ in range(loops):
            stored_keep = ~remove_mask
            drop = ~stored_keep
            parameter[drop] = 0

    def new_build_and_apply() -> None:
        for _ in range(loops):
            stored_remove = remove_mask
            parameter[stored_remove] = 0

    cases = (
        ("old apply", old_apply),
        ("new apply", new_apply),
        ("old build+apply", old_build_and_apply),
        ("new build+apply", new_build_and_apply),
    )
    timings = {name: [] for name, _ in cases}

    # Fault in pages and warm up boolean indexing before recording timings.
    parameter[remove_mask] = 0
    for trial in range(args.trials):
        order = cases if trial % 2 == 0 else tuple(reversed(cases))
        for name, fn in order:
            timings[name].append(time_call(fn))

    print(f"Python {platform.python_version()}, NumPy {np.__version__}")
    print(
        f"{args.params:,} total parameter applications "
        f"({loops} x {args.chunk_size:,}), float16, "
        f"{args.removal_fraction:.2%} removal"
    )
    print(f"Trials: {args.trials}")
    for name, values in timings.items():
        rendered = ", ".join(f"{value:.4f}" for value in values)
        print(
            f"{name:<20} median={statistics.median(values):.4f}s "
            f"trials=[{rendered}]"
        )

    old_apply_median = statistics.median(timings["old apply"])
    new_apply_median = statistics.median(timings["new apply"])
    old_full_median = statistics.median(timings["old build+apply"])
    new_full_median = statistics.median(timings["new build+apply"])
    print(f"Apply speedup:       {old_apply_median / new_apply_median:.3f}x")
    print(f"Build+apply speedup: {old_full_median / new_full_median:.3f}x")


if __name__ == "__main__":
    main()
