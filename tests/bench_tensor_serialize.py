"""Quick benchmark: tensor.tolist() vs numpy().tobytes() for serialization-sized tensors."""

from __future__ import annotations

import time
import msgpack
import lz4.frame
import torch


def bench(name: str, fn, n_warmup: int = 2, n_iter: int = 5) -> float:
    for _ in range(n_warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(n_iter):
        out = fn()
    elapsed = (time.perf_counter() - t0) / n_iter
    print(f"  {name:40s} {elapsed * 1000:8.2f} ms/iter")
    return elapsed


def main() -> None:
    shapes = [
        ("MLP-ish", (4, 20)),
        ("one Linear", (1, 512, 768)),
        ("12 layers sum", (1, 512, 768)),  # same shape, reported per-layer below
    ]

    print("Tensor serialization benchmark (fp32, CPU)\n")

    for label, shape in shapes:
        t = torch.randn(*shape)
        n_elem = t.numel()
        raw_bytes = n_elem * 4
        print(f"--- {label}  shape={shape}  numel={n_elem:,}  raw_fp32={raw_bytes/1e6:.2f} MB ---")

        def tolist_fn():
            return t.tolist()

        def tobytes_fn():
            return t.numpy().tobytes()

        def tolist_msgpack_fn():
            return msgpack.packb(t.tolist())

        def tobytes_msgpack_fn():
            rec = {"shape": list(t.shape), "dtype": str(t.dtype), "data": t.numpy().tobytes()}
            return msgpack.packb(rec)

        def tolist_lz4_fn():
            return lz4.frame.compress(msgpack.packb(t.tolist()))

        def tobytes_lz4_fn():
            rec = {"shape": list(t.shape), "dtype": str(t.dtype), "data": t.numpy().tobytes()}
            return lz4.frame.compress(msgpack.packb(rec))

        t_list = bench("tolist()", tolist_fn)
        t_bytes = bench("numpy().tobytes()", tobytes_fn)
        t_mp_list = bench("msgpack(tolist())", tolist_msgpack_fn)
        t_mp_bytes = bench("msgpack(bytes record)", tobytes_msgpack_fn)
        t_lz_list = bench("lz4(msgpack(tolist()))", tolist_lz4_fn)
        t_lz_bytes = bench("lz4(msgpack(bytes record))", tobytes_lz4_fn)

        blob_list = tolist_msgpack_fn()
        blob_bytes = tobytes_msgpack_fn()
        print(f"  {'msgpack size':40s} list={len(blob_list)/1e6:.2f} MB  bytes={len(blob_bytes)/1e6:.2f} MB")
        print(f"  {'tolist / tobytes speedup':40s} {t_list / t_bytes:.1f}x (convert only)")
        print(f"  {'lz4 path speedup':40s} {t_lz_list / t_lz_bytes:.1f}x (full serialize)")
        print()

    # Simulate dumping N transformer linears in one forward
    n_layers = 100
    shape = (1, 512, 768)
    tensors = [torch.randn(*shape) for _ in range(n_layers)]
    print(f"--- Simulated dump: {n_layers} layers x {shape} ---")

    def dump_tolist():
        return {f"layer.{i}": x.tolist() for i, x in enumerate(tensors)}

    def dump_bytes():
        return {
            f"layer.{i}": {"shape": list(x.shape), "dtype": str(x.dtype), "data": x.numpy().tobytes()}
            for i, x in enumerate(tensors)
        }

    def dump_tolist_lz4():
        d = dump_tolist()
        return lz4.frame.compress(msgpack.packb(d))

    def dump_bytes_lz4():
        d = dump_bytes()
        return lz4.frame.compress(msgpack.packb(d))

    t1 = bench(f"build {n_layers} x tolist dict", dump_tolist, n_iter=3)
    t2 = bench(f"build {n_layers} x bytes dict", dump_bytes, n_iter=3)
    t3 = bench(f"lz4+msgpack {n_layers} tolist", dump_tolist_lz4, n_iter=3)
    t4 = bench(f"lz4+msgpack {n_layers} bytes", dump_bytes_lz4, n_iter=3)
    print(f"  {'100-layer build speedup':40s} {t1/t2:.1f}x")
    print(f"  {'100-layer lz4 speedup':40s} {t3/t4:.1f}x")
    print(f"  {'file size tolist':40s} {len(dump_tolist_lz4())/1e6:.1f} MB")
    print(f"  {'file size bytes':40s} {len(dump_bytes_lz4())/1e6:.1f} MB")


if __name__ == "__main__":
    main()
