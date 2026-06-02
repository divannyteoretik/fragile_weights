from torch.utils.data import DataLoader
import torch
import numpy as np
import dataclasses
from dataclasses import dataclass
from itertools import product
from typing import Any
import os
import enum
import logging

import msgpack
import lz4.frame

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s %(levelname)s %(module)s %(funcName)s %(message)s",
)
log = logging.getLogger(__name__)


def save_experiment_data(experiment_data, fname):
    with open(fname, "wb") as f:
        msg_packed = msgpack.packb(experiment_data)
        msg_compressed = lz4.frame.compress(msg_packed)
        f.write(msg_compressed)


def load_experiment_data(fname):
    with open(fname, "rb") as f:
        msg_compressed = f.read()
        msg_packed = lz4.frame.decompress(msg_compressed)
        experiment_data = msgpack.unpackb(msg_packed, strict_map_key=False)
    return experiment_data


def pack_array(arr: np.ndarray) -> dict:
    arr = np.ascontiguousarray(arr)
    return {"shape": list(arr.shape), "dtype": arr.dtype.str, "data": arr.tobytes()}

def pack_tensor(t: torch.Tensor) -> dict:
    return pack_array(t.detach().cpu().contiguous().numpy())

def unpack_array(
    rec: dict,
    *,
    as_dtype: np.dtype | str | None = None,
) -> np.ndarray:
    """Load array from a pack_array/pack_tensor record.
    If as_dtype is None, return the stored dtype (bit-exact round-trip).
    If set (e.g. np.float32), decode with the stored dtype, then cast — avoids
    doing arithmetic in bf16/fp16 where reductions can overflow or lose precision.
    """
    storage_dt = np.dtype(rec["dtype"])
    arr = np.frombuffer(rec["data"], dtype=storage_dt).reshape(rec["shape"]).copy()
    if as_dtype is not None:
        arr = arr.astype(np.dtype(as_dtype))
    return arr


def convert_to_serializable(obj, chunk_size=1000):
    if isinstance(obj, (enum.Enum, enum.Flag)):
        # int value is not interpretable, but we can easily restore the original value
        # via EnumClass(int_value) when necessary
        res = obj.value  # TODO: add str() somewhere?
        return res
    elif isinstance(obj, torch.Tensor):
        return pack_tensor(obj)
    elif isinstance(obj, np.ndarray):
        return pack_array(obj)
    elif isinstance(obj, (list, tuple, set)):
        return [convert_to_serializable(x) for x in obj]
    elif isinstance(obj, dict):
        return {convert_to_serializable(k): convert_to_serializable(v) for k, v in obj.items()}
    elif dataclasses.is_dataclass(obj):
        # to_dict() comsumes **a lot** of memory (it takes it all), so we process it manually
        result = {}
        fields = dataclasses.fields(obj)
        for i in range(0, len(fields), chunk_size):
            chunk = fields[i : i + chunk_size]
            for field in chunk:
                value = getattr(obj, field.name)
                result[field.name] = convert_to_serializable(value)
        del obj
        return result
    elif isinstance(obj, (int, float, str, bool, type(None))):
        return obj
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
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
    }
    short_named_params = {}
    for k, v in named_params.items():
        if k in short_params_dict:
            k = short_params_dict[k]
        short_named_params[k] = v

    experiment_str_parts = map(lambda x: f"{x[0]}={x[1]}", short_named_params.items())
    res = "__".join(sorted(experiment_str_parts))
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
#   "layertype": [NamedGridSearchParam(name="norms_only", value=smth), NamedGridSearchParam(name="linear_only", value=smth_else)],
#   "n_blocks_to_hook": [NamedGridSearchParam(name="1", value=1), NamedGridSearchParam(name="2", value=2)
# }
# Then, we can describe experiment with strings like "layertype=norms_only__n_blocks_to_hook=1"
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


def get_array_info(arr):
    np_functions = [np.min, np.mean, np.median, np.max]
    torch_functions = [torch.min, torch.mean, torch.median, torch.max]

    if isinstance(arr, list):
        arr = np.array(arr)

    if isinstance(arr, torch.Tensor):
        functions = torch_functions
    elif isinstance(arr, np.ndarray):
        functions = np_functions
    else:
        raise ValueError(f"Unsupported type: {type(arr)}")

    if isinstance(arr, torch.Tensor):
        sorted_arr = np.sort(arr.flatten())
        n_elements = arr.numel()
    elif isinstance(arr, np.ndarray):
        sorted_arr = np.sort(arr.flatten())
        n_elements = arr.size
    else:
        raise ValueError(f"Unsupported type: {type(arr)}")

    res = f"n_elements: {n_elements}; "
    for func in functions:
        res += f"{func.__name__}: {func(arr)}; "

    res += f"99 percentile: {np.percentile(sorted_arr, 99)} "
    res += f"top 20: {sorted_arr[-20:]} "
    if len(sorted_arr) < 50:
        return res
    res += f"top 50th: {sorted_arr[-50]} "
    if len(sorted_arr) < 100:
        return res
    res += f"top 100th: {sorted_arr[-100]} "
    if len(sorted_arr) < 500:
        return res
    res += f"top 500th: {sorted_arr[-500]} "
    if len(sorted_arr) < 1000:
        return res
    res += f"top 1000th: {sorted_arr[-1000]} "
    if len(sorted_arr) < 2000:
        return res
    res += f"top 2000th: {sorted_arr[-2000]} "
    return res
