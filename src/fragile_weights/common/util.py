import dataclasses
import enum
import gc
import hashlib
import json
import logging
import math
import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any, Callable, TypeVar

import lz4.frame
import msgpack
import numpy as np
import torch
import torch.nn as nn
import zstandard

T = TypeVar("T")

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s %(levelname)s %(module)s %(funcName)s %(message)s",
)
log = logging.getLogger(__name__)


def torch_dtype(name: str) -> torch.dtype:
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[name]


def free_accelerator_memory() -> None:
    """Collect model cycles and release unused accelerator allocator caches."""
    collected = gc.collect()
    released: list[str] = []
    for name in ("cuda", "npu", "mps"):
        backend = getattr(torch, name, None)
        empty_cache = getattr(backend, "empty_cache", None)
        if empty_cache is None:
            continue

        if name == "mps":
            availability_backend = getattr(torch.backends, "mps", None)
        else:
            availability_backend = backend
        is_available = getattr(availability_backend, "is_available", None)
        if is_available is None or not is_available():
            continue

        empty_cache()
        released.append(name)
    log.info(
        "released model memory: collected %d objects; cleared %s caches",
        collected,
        ", ".join(released) if released else "no accelerator",
    )


class CountingWriter:
    def __init__(self, f):
        self.f = f
        self.bytes_written = 0

    def write(self, data):
        self.bytes_written += len(data)
        return self.f.write(data)


@dataclass
class LZ4MsgpackStats:
    bytes_packed: int = 0
    bytes_compressed: int = 0

    def __add__(self, other: "LZ4MsgpackStats") -> "LZ4MsgpackStats":
        return LZ4MsgpackStats(
            bytes_packed=self.bytes_packed + other.bytes_packed,
            bytes_compressed=self.bytes_compressed + other.bytes_compressed,
        )


def save_lz4_msgpack_obj(obj, fname):
    with lz4.frame.open(fname, "wb") as f:
        writer = CountingWriter(f)
        msgpack.pack(obj, writer)
    compressed_size = os.path.getsize(fname)
    return LZ4MsgpackStats(
        bytes_packed=writer.bytes_written,
        bytes_compressed=compressed_size,
    )


def load_lz4_msgpack_obj(fname):
    with lz4.frame.open(fname, "rb") as f:
        obj = msgpack.unpack(
            f,
            strict_map_key=False,
            #  max_bin_len=2**31 - 1,
            #  max_buffer_size=0,
        )
    return obj


def pack_array(arr: np.ndarray) -> dict:
    arr = np.ascontiguousarray(arr)
    record = {"shape": list(arr.shape), "dtype": arr.dtype.str}
    if arr.dtype == np.bool_:
        record["bitpacked"] = True
        record["data"] = np.packbits(arr.reshape(-1), bitorder="little").tobytes()
    else:
        record["data"] = arr.tobytes()
    return record


def pack_array_compressed(arr: np.ndarray) -> bytes:
    packed = pack_array(arr)
    return lz4.frame.compress(msgpack.packb(packed))


def unpack_array_compressed(some_bytes: bytes) -> np.ndarray:
    uncompressed_bytes = lz4.frame.decompress(some_bytes)
    unpacked = msgpack.unpackb(uncompressed_bytes, strict_map_key=False)
    return unpack_array(unpacked)


def pack_tensor(t: torch.Tensor) -> dict:
    t = t.detach().cpu().contiguous()
    if t.dtype == torch.bfloat16:
        # NumPy has no native bfloat16 dtype. Store its exact 16-bit IEEE
        # representation and expand it to float32 only when loading as NumPy.
        storage_dtype = np.dtype("<u2")
        raw = np.asarray(
            t.view(torch.int16).numpy().view(np.uint16), dtype=storage_dtype
        )
        return {
            "shape": list(t.shape),
            "dtype": "bfloat16",
            "storage_dtype": storage_dtype.str,
            "data": raw.tobytes(),
        }
    return pack_array(t.numpy())


def unpack_array(
    rec: dict,
    *,
    as_dtype: np.dtype | str | None = None,
) -> np.ndarray:
    """Load a NumPy array from a pack_array/pack_tensor record.

    BF16 tensors are stored bit-exactly in 16 bits per element and expanded to
    NumPy float32 on load. Other arrays retain their stored dtype unless
    ``as_dtype`` requests a cast.
    """
    shape = tuple(int(size) for size in rec["shape"])
    if rec["dtype"] == "bfloat16":
        storage_dt = np.dtype(rec.get("storage_dtype", "<u2"))
        bf16_bits = np.frombuffer(rec["data"], dtype=storage_dt)
        fp32_bits = bf16_bits.astype(np.uint32) << 16
        arr = np.reshape(fp32_bits.view(np.float32), shape).copy()
    else:
        storage_dt = np.dtype(rec["dtype"])
        if rec.get("bitpacked", False):
            if storage_dt != np.dtype(np.bool_):
                raise ValueError("only boolean arrays may use bitpacked storage")
            unpacked = np.unpackbits(
                np.frombuffer(rec["data"], dtype=np.uint8),
                count=math.prod(shape),
                bitorder="little",
            ).view(np.bool_)
            arr = np.reshape(unpacked, shape)
        else:
            unpacked = np.frombuffer(rec["data"], dtype=storage_dt)
            arr = np.reshape(unpacked, shape).copy()
    if as_dtype is not None:
        arr = arr.astype(np.dtype(as_dtype))
    return arr


def chunked_topk(
    parameter1: torch.Tensor,
    parameter2: torch.Tensor,
    score_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    k: int,
    already_removed: set[int],
    chunk_size: int = 4_000_000,
):
    candidate_values = []
    candidate_indices = []
    assert parameter1.shape == parameter2.shape, (
        "parameter1 and parameter2 must have the same shape"
    )
    if parameter1.ndim > 1:
        flat_parameter1 = parameter1.detach().view(-1)
    else:
        flat_parameter1 = parameter1.detach()

    if parameter2.ndim > 1:
        flat_parameter2 = parameter2.detach().view(-1)
    else:
        flat_parameter2 = parameter2.detach()

    for chunk_start in range(0, flat_parameter1.numel(), chunk_size):
        chunk_end = min(chunk_start + chunk_size, flat_parameter1.numel())
        scores = score_fn(
            flat_parameter1[chunk_start:chunk_end],
            flat_parameter2[chunk_start:chunk_end],
        )
        removed_in_chunk = [
            idx - chunk_start
            for idx in already_removed
            if chunk_start <= idx < chunk_end
        ]
        if removed_in_chunk:
            scores[
                torch.tensor(removed_in_chunk, device=scores.device, dtype=torch.long)
            ] = -float("inf")
        kk = min(k, scores.numel())
        top_vals, top_idx = torch.topk(scores, kk)
        finite = torch.isfinite(top_vals)
        if not finite.any():
            continue

        candidate_values.extend(top_vals[finite].detach().float().cpu().tolist())
        candidate_indices.extend(top_idx[finite].detach().cpu().tolist())

    candidate_val_idx_pairs = list(zip(candidate_values, candidate_indices))
    candidate_val_idx_pairs.sort(key=lambda x: abs(x[0]), reverse=True)
    return candidate_val_idx_pairs[:k]


def convert_to_serializable(obj):
    if isinstance(obj, (enum.Enum, enum.Flag)):
        # int value is not interpretable, but we can easily restore the original value
        # via EnumClass(int_value) when necessary
        res = obj.value  # TODO: add str() somewhere?
        return res
    if isinstance(obj, Path):
        return str(obj)
    elif isinstance(obj, torch.Tensor):
        return pack_tensor(obj)
    elif isinstance(obj, np.ndarray):
        return pack_array(obj)
    elif isinstance(obj, (list, tuple, set)):
        return [convert_to_serializable(x) for x in obj]
    elif isinstance(obj, dict):
        return {
            convert_to_serializable(k): convert_to_serializable(v)
            for k, v in obj.items()
        }
    elif dataclasses.is_dataclass(obj):
        # to_dict() comsumes **a lot** of memory (it takes it all),
        # so we process it manually
        result = {}
        field_arr = dataclasses.fields(obj)
        for field in field_arr:
            value = getattr(obj, field.name)
            result[field.name] = convert_to_serializable(value)
        return result
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, (int, float, str, bool, type(None))):
        return obj
    elif isinstance(obj, torch.dtype):
        return str(obj)
    elif callable(obj):
        return obj.__name__
    elif isinstance(obj, bytes):
        return obj
    else:
        raise TypeError(f"Unsupported type: {type(obj)}")


def get_short_fname_from_named_params(named_params: dict[str, str]) -> str:
    # To have shorter file names (otherwise FS won't allow us to create them)
    # hash(exp_params) would give us shorter names with arbitrary number of params,
    # but I prefer to have readable fnames
    # Be aware that long model names will make fnames too long
    # (too long is >255 chars)
    short_params_dict = {
        "get_weights_fn": "w_fn",
        "get_activations_fn": "la_fn",
        "get_weights_fn_params": "w_params",
        "get_activations_fn_params": "la_params",
        "k_weights_per_iteration": "w_per_iter",
        "k_activations_per_iteration": "la_per_iter",
        "la_layer_type": "la_layers",
        "block_selection": "blocks",
        "input_tokens_type": "input",
        "process_maxtoken_only": "maxtoken_only",
        "n_iterations": "n_iters",
        "deterministic": "dtmnstc",
        "device_map": "devmap",
        "gradient_checkpointing": "grad_ckpt",
        "streaming_topk": "stream_topk",
        "score_chunk_size": "chunk_sz",
        "eval_batch_size": "eval_bs",
        "calib_batch_size": "calib_bs",
        "grad_source": "grad_src",
        "modify_eval_every_n_iters": "meval_every",
        "modify_n_iters": "mniters",
        "modify_target_accuracy": "mtacc",
        "modify_k_per_iter": "mkperiter",
        "revert_modifications": "revert",
        "unique_modifications": "unique",
        "modify_fn": "modify_fn",
        "optimizer": "opt",
        "modify_criteria": "mcrit",
        "modify_params": "mparams",
        "randomize_x_factor": "rand_x",
    }
    short_named_params = {}
    for k, v in named_params.items():
        if k in short_params_dict:
            k = short_params_dict[k]
        if isinstance(v, bool):
            v = int(v)
        short_named_params[k] = v

    if "model" in short_named_params:
        short_named_params["model"] = short_named_params["model"].split("/")[-1]

    experiment_str_parts = map(lambda x: f"{x[0]}={x[1]}", short_named_params.items())

    res = "__".join(sorted(experiment_str_parts))
    if len(res) >= 240:
        hash = hashlib.sha256(res.encode()).hexdigest()
        res = f"{res[:200]}___hash={hash[:8]}"
    return res


def remove_la_weights_and_inputs(inference_info):
    if isinstance(inference_info, dict):
        for large_activation in inference_info["activation_info"]["large_activations"]:
            large_activation["inputs"] = None
            large_activation["weights"] = None
    else:
        if isinstance(inference_info.activation_info, dict):
            large_activations = inference_info.activation_info["large_activations"]
        else:
            large_activations = inference_info.activation_info.large_activations
        for large_activation in large_activations:
            if isinstance(large_activation, dict):
                large_activation["inputs"] = None
                large_activation["weights"] = None
            else:
                large_activation.inputs = None
                large_activation.weights = None


def argmax_multidim(arr):
    if isinstance(arr, torch.Tensor):
        argmax_flattened = torch.argmax(arr.abs().flatten())
        return tuple(map(int, torch.torch.unravel_index(argmax_flattened, arr.shape)))
    elif isinstance(arr, np.ndarray):
        argmax_flattened = np.argmax(np.abs(arr).flatten())
        return tuple(map(int, np.unravel_index(argmax_flattened, arr.shape)))
    else:
        raise ValueError(f"Unsupported type: {type(arr)}")


def get_maxtoken_data(activations, inputs=None, token_dim=1):
    activations_argmax = argmax_multidim(activations)
    # log.info(f"activations_argmax: {activations_argmax}")
    # if inputs is not None:
    #     log.info(f"inputs shape: {inputs.shape}")
    # log.info(f"activations shape: {activations.shape}")

    # WARNING: we select everything with slices since we have to preserve
    # the original len(shape(activations))
    # If activations shape is different the filter_repeating_activations
    # function will not work
    n_dims_before = len(activations.shape)
    token_argmax = activations_argmax[token_dim]

    # create a list of slice objects, all full slices except for token_dim
    slices = []
    token_dim_nonnegative = (
        token_dim if token_dim >= 0 else len(activations.shape) + token_dim
    )
    token_dim = token_dim_nonnegative
    for i in range(len(activations.shape)):
        if i == token_dim:
            cur_slice = slice(token_argmax, token_argmax + 1)
            slices.append(cur_slice)
        else:
            cur_slice = slice(None)
            slices.append(cur_slice)
    slices = tuple(slices)
    activations = activations[slices]
    if inputs is not None:
        inputs = inputs[slices]
    n_dims_after = len(activations.shape)
    assert n_dims_after == n_dims_before, "n_dims_after != n_dims_before"
    assert activations.shape[token_dim] == 1, "activations.shape[token_dim] != 1"
    # log.info(f"after argmax")
    # log.info(f"activations_argmax: {activations_argmax}")
    # if inputs is not None:
    #     log.info(f"inputs shape: {inputs.shape}")
    # log.info(f"activations shape: {activations.shape}")

    if inputs is not None:
        return activations, inputs
    else:
        return activations


# works for lists and tuples, too
def get_dict_structure(d, max_dict_len=10, max_list_len=10):
    if isinstance(d, dict):
        if len(d) > max_dict_len:
            return str(type(d))
        return {
            k: get_dict_structure(v, max_dict_len, max_list_len) for k, v in d.items()
        }
    elif isinstance(d, list):
        if len(d) > max_list_len:
            return str(type(d))
        return [get_dict_structure(x, max_dict_len, max_list_len) for x in d]
    elif isinstance(d, tuple):
        if len(d) > max_list_len:
            return str(type(d))
        return tuple(get_dict_structure(x, max_dict_len, max_list_len) for x in d)
    else:
        return str(type(d))


def lists_to_tuples(obj):
    if isinstance(obj, dict):
        return {k: lists_to_tuples(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return tuple([lists_to_tuples(v) for v in obj])


@dataclass
class NamedGridSearchParam:
    name: str
    value: Any


# layertype = {"norms_only": smth "linear_only": smth_else}
# n_blocks_to_hook = [1, 2]
# grid_search_dict = {"layertype": layertype, "n_blocks_to_hook": n_blocks_to_hook}
# grid_search_dict_named = paramdict_to_named_paramdict(grid_search_dict)
# result:
# {
#   "layertype": [NamedGridSearchParam(name="norms_only", value=smth),
#                 NamedGridSearchParam(name="linear_only", value=smth_else)],
#   "n_blocks_to_hook": [NamedGridSearchParam(name="1", value=1),
#                        NamedGridSearchParam(name="2", value=2)
# }
# Then, we can describe experiment with strings like
# "layertype=norms_only__n_blocks_to_hook=1"
# and also save readable experiment info in a file
def paramdict_to_named_paramdict(grid_search_dict):
    res = {}
    for param_name, param_values in grid_search_dict.items():
        if isinstance(param_values, dict):
            res[param_name] = [
                NamedGridSearchParam(name=k, value=v) for k, v in param_values.items()
            ]
        elif isinstance(param_values, list):
            res[param_name] = [
                NamedGridSearchParam(name=str(v), value=v) for v in param_values
            ]
        else:
            raise ValueError(f"Invalid type: {type(param_values)}")
    return res


def dataclass_from_config(
    cls: type[T],
    config: Mapping[str, Any] | object,
) -> T:
    """Build a dataclass from matching config values, ignoring extra values.

    Missing values are omitted so that dataclass defaults and default factories
    are applied normally. The generated ``__init__`` reports any missing
    required fields.
    """
    if not isinstance(cls, type) or not dataclasses.is_dataclass(cls):
        raise TypeError(f"expected a dataclass type, got {cls!r}")

    config_values = dict(config) if isinstance(config, Mapping) else vars(config)
    init_values = {
        field.name: config_values[field.name]
        for field in dataclasses.fields(cls)
        if field.init and field.name in config_values
    }
    return cls(**init_values)


def config_to_dict(config: Mapping[str, Any] | object) -> dict[str, Any]:
    if isinstance(config, Mapping):
        return dict(config)
    try:
        return dict(vars(config))
    except TypeError as error:
        raise TypeError("config must be a mapping or namespace-like object") from error


def grid_search_named(param_grid, experiment_fn):
    param_grid = paramdict_to_named_paramdict(param_grid)
    param_names = param_grid.keys()
    param_values = param_grid.values()

    values_combinations = list(product(*param_values))
    n_experiments = len(values_combinations)
    log.info(f"n_experiments: {n_experiments}")
    for values in values_combinations:
        # print(f"values: {values}")
        # print(f"param_names: {param_names}")
        # print()
        param_vals = [v.value for v in values]
        param_val_names = [v.name for v in values]
        param_val_names_dict = dict(zip(param_names, param_val_names))
        param_vals_dict = dict(zip(param_names, param_vals))
        # print(f"param names: {param_val_names_dict}")
        # print(f"param vals: {param_vals_dict}")

        experiment_info = {
            "experiment_params": param_vals_dict,
            "experiment_params_names": param_val_names_dict,
        }
        # log.info(f"experiment_info: {convert_to_serializable(experiment_info)}")
        experiment_fn(experiment_info)

    return n_experiments


# to estimate the number of experiments
def nothing(*args, **kwargs):
    # print(f"args: {args}, kwargs: {kwargs}")
    pass


def get_array_stats_torch(arr: torch.Tensor) -> dict[str, float | None]:
    top_20 = None
    if arr.numel() >= 20:
        top_20 = torch.topk(arr.flatten(), 20).values[-1]

    arr_flattened = arr.detach().flatten()
    res = {
        "min": torch.min(arr_flattened).item(),
        "mean": torch.mean(arr_flattened).item(),
        "median": torch.median(arr_flattened).item(),
        "max": torch.max(arr_flattened).item(),
        "percentile_99": torch.quantile(arr_flattened, 0.99).item(),
        "top_20": top_20,
    }
    return {k: float(v) if v is not None else None for k, v in res.items()}


def get_array_stats_np(arr: np.ndarray) -> dict[str, float | None]:
    # TODO: uncomment this when numpy 2.6 is released
    # top_20 = np.top_k(arr.flatten(), 20).values
    # top_50 = np.top_k(arr.flatten(), 50).values

    arr_flattened = arr.flatten()
    sorted_arr = np.sort(arr.flatten())
    top_20 = None
    if len(sorted_arr) >= 20:
        top_20 = sorted_arr[-20]
    return {
        "min": np.min(arr_flattened),
        "mean": np.mean(arr_flattened),
        "median": np.median(arr_flattened),
        "max": np.max(arr_flattened),
        "percentile_99": np.percentile(arr_flattened, 99),
        "top_20": top_20,
    }


def get_array_stats(arr: torch.Tensor | np.ndarray | list) -> dict[str, float | None]:
    if isinstance(arr, torch.Tensor):
        return get_array_stats_torch(arr)
    elif isinstance(arr, np.ndarray):
        return get_array_stats_np(arr)
    elif isinstance(arr, list):
        return get_array_stats_np(np.array(arr))
    else:
        raise ValueError(f"Unsupported type: {type(arr)}")


def get_module_embeddings(module: nn.Module) -> nn.Module | None:
    # pleasing the type checker
    # it's basically module.get_output_embeddings()
    # but we add those checks since nn.Module might be a Tensor
    get_output_embeddings = getattr(module, "get_output_embeddings", None)
    output_embeddings = (
        get_output_embeddings() if callable(get_output_embeddings) else None
    )
    output_embeddings = (
        output_embeddings if isinstance(output_embeddings, nn.Module) else None
    )
    return output_embeddings


def write_json(obj: Any, path: Path | str, *, compression_level: int = 6) -> None:
    """Publish JSON atomically, compressing paths ending in ``.zst``."""
    path = Path(path)
    # Keep the temporary file on the same filesystem so replace is atomic.
    fd, temporary_path = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    os.close(fd)
    try:
        if path.suffix.lower() == ".zst":
            stream = zstandard.open(
                temporary_path,
                "wt",
                encoding="utf-8",
                cctx=zstandard.ZstdCompressor(level=compression_level),
            )
        else:
            stream = open(temporary_path, "w", encoding="utf-8")
        with stream as f:
            json.dump(obj, f, indent=2, sort_keys=True, default=str)
            f.flush()

        # we need a separate `with` since one of the above branches words
        # with zstd stream, while we need a file for fsync
        with open(temporary_path, "rb") as f:
            os.fsync(f.fileno())
        os.replace(temporary_path, path)
    finally:
        Path(temporary_path).unlink(missing_ok=True)


def load_json(path: Path | str) -> Any:
    """Load plain JSON or a zstd-compressed ``.zst`` JSON file."""
    path = Path(path)
    if path.suffix.lower() == ".zst":
        stream = zstandard.open(path, "rt", encoding="utf-8")
    else:
        stream = open(path, "r", encoding="utf-8")
    with stream as f:
        return json.load(f)
