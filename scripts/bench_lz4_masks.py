#!/usr/bin/env python3
"""Benchmark LZ4 on random boolean masks with different sparsities.

Examples:
    python scripts/bench_lz4_masks.py
    python scripts/bench_lz4_masks.py --size-mib 1024 --repeats 5
    python scripts/bench_lz4_masks.py --mode bitpacked

The ``wrapped`` mode measures the legacy byte-per-boolean msgpack + LZ4
representation. The ``lz4`` mode measures lz4.frame itself without the
msgpack/array-copy overhead. The ``bitpacked`` mode mirrors the current
util.pack_array_compressed() path: NumPy packbits, msgpack, then LZ4. Its
timings also include msgpack decoding and NumPy unpackbits.
"""

from __future__ import annotations

import argparse
import gc
import statistics
import time
from collections.abc import Callable

import lz4.frame
import msgpack
import numpy as np


CASES = (
    ("all zeroes", 0),
    ("99% zeroes", 1),
    ("90% zeroes", 10),
    ("50% zeroes", 50),
)


def make_mask(size: int, ones_percent: int, rng: np.random.Generator) -> np.ndarray:
    if ones_percent == 0:
        return np.zeros(size, dtype=np.bool_)

    # Generate uint8 values in place, then turn them into random 0/1 values
    # without allocating the much larger float array produced by rng.random().
    values = rng.integers(0, 100, size=size, dtype=np.uint8)
    np.less(values, ones_percent, out=values)
    return values.view(np.bool_)


def compress_lz4(mask: np.ndarray) -> bytes:
    return lz4.frame.compress(mask)


def compress_wrapped(mask: np.ndarray) -> bytes:
    # This intentionally includes the copies and serialization performed by
    # fragile_weights.common.util.pack_array_compressed().
    packed = {
        "shape": list(mask.shape),
        "dtype": mask.dtype.str,
        "data": mask.tobytes(),
    }
    return lz4.frame.compress(msgpack.packb(packed))


def compress_bitpacked(mask: np.ndarray) -> bytes:
    packed = {
        "shape": list(mask.shape),
        "dtype": mask.dtype.str,
        "bitpacked": True,
        "data": np.packbits(mask, bitorder="little").tobytes(),
    }
    return lz4.frame.compress(msgpack.packb(packed))


def decompress_lz4(compressed: bytes) -> None:
    lz4.frame.decompress(compressed)


def decompress_wrapped(compressed: bytes) -> None:
    packed = msgpack.unpackb(lz4.frame.decompress(compressed), strict_map_key=False)
    np.frombuffer(packed["data"], dtype=np.dtype(packed["dtype"])).reshape(
        packed["shape"]
    )


def decompress_bitpacked(compressed: bytes, size: int) -> None:
    record = msgpack.unpackb(
        lz4.frame.decompress(compressed), strict_map_key=False
    )
    packed = np.frombuffer(record["data"], dtype=np.uint8)
    np.unpackbits(packed, count=size, bitorder="little").reshape(record["shape"])


def time_call(fn: Callable[[], object], warmups: int, repeats: int) -> list[float]:
    for _ in range(warmups):
        result = fn()
        del result

    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = fn()
        timings.append(time.perf_counter() - start)
        del result
    return timings


def benchmark_mode(
    mode: str,
    mask: np.ndarray,
    warmups: int,
    repeats: int,
) -> tuple[int, float, float]:
    if mode == "lz4":
        compress = lambda: compress_lz4(mask)
        decompress = decompress_lz4
    elif mode == "wrapped":
        compress = lambda: compress_wrapped(mask)
        decompress = decompress_wrapped
    else:
        compress = lambda: compress_bitpacked(mask)
        decompress = lambda data: decompress_bitpacked(data, mask.size)

    compression_times = time_call(compress, warmups, repeats)
    compressed = compress()
    decompression_times = time_call(
        lambda: decompress(compressed), warmups, repeats
    )
    return (
        len(compressed),
        statistics.median(compression_times),
        statistics.median(decompression_times),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--size-mib",
        type=int,
        default=256,
        help="uncompressed mask size per case in MiB (default: 256)",
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--mode",
        choices=("lz4", "wrapped", "bitpacked", "all", "both"),
        default="all",
        help=(
            "benchmark raw LZ4, the project wrapper, packed bits, or all "
            "representations (default: all; both is an alias for all)"
        ),
    )
    args = parser.parse_args()

    if args.size_mib <= 0 or args.repeats <= 0 or args.warmups < 0:
        parser.error(
            "size-mib and repeats must be positive; warmups cannot be negative"
        )

    size = args.size_mib * 2**20
    modes = (
        ("lz4", "wrapped", "bitpacked")
        if args.mode in ("all", "both")
        else (args.mode,)
    )
    rng = np.random.default_rng(args.seed)

    print(f"Input per case: {args.size_mib} MiB; repeats: {args.repeats}")
    print(f"lz4={lz4.__version__ if hasattr(lz4, '__version__') else 'unknown'}")
    print("Ratios and rates use the original one-byte-per-boolean mask size.")
    print()
    print(
        f"{'case':<15} {'mode':<8} {'ones':>8} {'output':>11} "
        f"{'ratio':>9} {'compress':>13} {'decompress':>13}"
    )
    print("-" * 84)

    for label, ones_percent in CASES:
        mask = make_mask(size, ones_percent, rng)
        actual_ones = float(mask.mean())
        for mode in modes:
            compressed_size, compression_s, decompression_s = benchmark_mode(
                mode, mask, args.warmups, args.repeats
            )
            ratio = mask.nbytes / compressed_size
            compression_gbps = mask.nbytes / compression_s / 1e9
            decompression_gbps = mask.nbytes / decompression_s / 1e9
            print(
                f"{label:<15} {mode:<8} {actual_ones:>7.2%} "
                f"{compressed_size / 2**20:>9.2f} MiB {ratio:>8.1f}x "
                f"{compression_gbps:>10.2f} GB/s "
                f"{decompression_gbps:>10.2f} GB/s"
            )
        del mask
        gc.collect()


if __name__ == "__main__":
    main()
