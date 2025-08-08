from torch.utils.data import DataLoader
import torch
import numpy as np
import dataclasses
from dataclasses import dataclass
from itertools import product
from typing import Any
import os
import enum
from datasets import load_dataset
import logging
from lm_eval import simple_evaluate
import lm_eval

from transformers import AutoModelForCausalLM, Gemma3ForCausalLM

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s %(levelname)s %(module)s %(funcName)s %(message)s",
)
log = logging.getLogger(__name__)


def convert_to_serializable(obj, chunk_size=100):
    if isinstance(obj, (enum.Enum, enum.Flag)):
        # int value is not interpretable, but we can easily restore the original value
        # via EnumClass(int_value) when necessary
        res = obj.value  # TODO: add str() somewhere?
        return res
    elif isinstance(obj, torch.Tensor):
        if obj.is_cuda:
            obj = obj.cpu()
        return obj.item() if obj.numel() == 1 else obj.tolist()
    elif isinstance(obj, np.ndarray):
        return obj.item() if obj.size == 1 else obj.tolist()
    # process lists and dicts in chunks
    # TODO: check that we really need to process them in chunks.
    # I added it because I thought that list comprehension would be too memory-intensive
    elif isinstance(obj, (list, tuple)):
        result = []
        for i in range(0, len(obj), chunk_size):
            chunk = obj[i : i + chunk_size]
            for x in chunk:
                result.append(convert_to_serializable(x))
            del chunk
        return result
    elif isinstance(obj, dict):
        result = {}
        items = list(obj.items())
        for i in range(0, len(items), chunk_size):
            chunk = items[i : i + chunk_size]
            for k, v in chunk:
                k = convert_to_serializable(k)
                result[k] = convert_to_serializable(v)
            del chunk
        return result
    elif isinstance(obj, set):
        result = []
        for x in obj:
            result.append(convert_to_serializable(x))
        return result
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
    else:
        raise TypeError(f"Unsupported type: {type(obj)}")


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

    # Create a list of slice objects, all full slices except for token_dim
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


def eval_tasks(model, tasks, limit=None):
    model_eval_wrapped = lm_eval.models.huggingface.HFLM(pretrained=model)
    results = simple_evaluate(
        model=model_eval_wrapped,
        tasks=tasks,
        cache_requests=True,
        # num_fewshot=0,
        limit=limit,
    )
    return results


def get_dict_structure(d):
    if isinstance(d, dict):
        return {k: get_dict_structure(v) for k, v in d.items()}
    elif isinstance(d, (list, tuple)):
        return [get_dict_structure(x) for x in d]
    else:
        return str(type(d))


# device_map = infer_auto_device_map(my_model, max_memory={0: "48GiB", "cpu": "10GiB"})
# I can't make device_map="auto" work: the results are different from launch to launch
# even with the same seed. Meanwhile I get the same results with a single cpu/gpu
def load_model(checkpoint, dtype=torch.bfloat16, device_map=None):
    if "gemma-3" in checkpoint:
        log.warning(f"IGNORING dtype={dtype} for gemma-3 models")
        model = Gemma3ForCausalLM.from_pretrained(
            checkpoint,
            torch_dtype=torch.bfloat16,
            device_map=device_map,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            checkpoint,
            # torch_dtype=torch.float16,
            torch_dtype=dtype,
            device_map=device_map,
            # offload_folder="offload_folder",
            # offload_state_dict=True,  # offload weights to disk
            # low_cpu_mem_usage=True
        )

    if device_map is None:
        device = "cpu"
        if torch.cuda.is_available():
            device = "cuda"
        if torch.backends.mps.is_available():
            device = "mps"
        model.to(device)
    return model


def collate_fn_codeparrot(batch, tokenizer):
    # Move the collate function logic here
    # This should contain the same logic that was inside get_collate_fn_codeparrot
    texts = [item["text"] for item in batch]
    encodings = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
    return encodings


def get_collate_fn_codeparrot(tokenizer):
    return lambda batch: collate_fn_codeparrot(batch, tokenizer)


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
    param_names = param_grid.keys()
    param_values = param_grid.values()

    values_combinations = list(product(*param_values))
    log.info(f"n_experiments: {len(values_combinations)}")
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
            # "named_params" probably would be better
            "experiment_params_names": param_val_names_dict,
        }
        # log.info(f"experiment_info: {convert_to_serializable(experiment_info)}")
        experiment_fn(experiment_info)


# TODO?: either receive a loaded dataset, or cache loaded datasets in a global dict?
# taken from https://github.com/huggingface/evaluate/blob/main/measurements/perplexity/perplexity.py#L193
PPL_DATASET_CACHE = {}


def compute_perplexity(
    model,
    tokenizer,
    dataset_name,
    dataset_subset=None,
    dataset_field="text",
    dataset_partition="test",
    seed=0,
    limit=None,
    batch_size=2,
    max_length=512,
    add_start_token=True,
    use_dataloader=False,
    n_dataloader_workers=2,
):
    dataset_params = (dataset_name, dataset_subset, dataset_partition, limit)
    if dataset_params not in PPL_DATASET_CACHE:
        log.info(f"Loading dataset: {dataset_name} {dataset_subset}")
        dataset = load_dataset(dataset_name, dataset_subset)[dataset_partition]
        log.info(f"dataset: {dataset}")
        if limit is not None and dataset.num_rows > limit:
            dataset = dataset.train_test_split(test_size=limit, seed=seed)["test"]
        PPL_DATASET_CACHE[dataset_params] = dataset
    else:
        dataset = PPL_DATASET_CACHE[dataset_params]

    data = dataset[dataset_field]

    # TODO: fix `The current process just got forked, after parallelism has already been used. Disabling parallelism to avoid deadlocks...`
    if use_dataloader:

        def collate_fn(batch):
            texts = [item[dataset_field] for item in batch]
            encodings = tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
                return_attention_mask=True,
            )
            return encodings

        data = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            pin_memory=True,
            num_workers=n_dataloader_workers,
        )

    device = next(model.parameters()).device.type

    # if batch_size > 1 (which generally leads to padding being required), and
    # if there is not an already assigned pad_token, assign an existing
    # special token to also be the padding token
    if tokenizer.pad_token is None and batch_size > 1:
        existing_special_tokens = list(tokenizer.special_tokens_map_extended.values())
        # check that the model already has at least one special token defined
        assert len(existing_special_tokens) > 0, (
            "If batch_size > 1, model must have at least one special token to use for padding. Please use a different model or set batch_size=1."
        )
        # assign one of the special tokens to also be the pad token
        tokenizer.add_special_tokens({"pad_token": existing_special_tokens[0]})

    if add_start_token and max_length:
        # leave room for <BOS> token to be added:
        # assert (
        #     tokenizer.bos_token is not None
        # ), "Input model must already have a BOS token if using add_start_token=True. Please use a different model, or set add_start_token=False"
        max_tokenized_len = max_length - 1
        if tokenizer.bos_token is None:
            log.warning("tokenizer.bos_token is None, setting add_start_token=False")
            add_start_token = False
    else:
        max_tokenized_len = max_length

    if use_dataloader:
        data_iter = data
    else:
        encodings = tokenizer(
            data,
            add_special_tokens=False,
            padding=True,
            truncation=True if max_tokenized_len else False,
            max_length=max_tokenized_len,
            return_tensors="pt",
            return_attention_mask=True,
        ).to(device)

        encoded_texts = encodings["input_ids"]
        attn_masks = encodings["attention_mask"]
        data_iter = range(0, len(encoded_texts), batch_size)

        # check that each input is long enough:
        if add_start_token:
            assert torch.all(torch.ge(attn_masks.sum(1), 1)), (
                "Each input text must be at least one token long."
            )
        else:
            assert torch.all(torch.ge(attn_masks.sum(1), 2)), (
                "When add_start_token=False, each input text must be at least two tokens long. Run with add_start_token=True if inputting strings of only one token, and remove all empty input strings."
            )

    ppls = []
    loss_fct = torch.nn.CrossEntropyLoss(reduction="none")

    total_loss = np.float64(0.0)
    n_tokens = np.int64(0)

    for iter in data_iter:
        if not use_dataloader:
            end_index = min(iter + batch_size, len(encoded_texts))
            encoded_batch = encoded_texts[iter:end_index]
            attn_mask = attn_masks[iter:end_index]
        else:
            iter = {k: v.to(device) for k, v in iter.items()}
            encoded_batch = iter["input_ids"]
            attn_mask = iter["attention_mask"]

        if add_start_token:
            bos_tokens_tensor = torch.tensor(
                [[tokenizer.bos_token_id]] * encoded_batch.size(dim=0)
            ).to(device)
            encoded_batch = torch.cat([bos_tokens_tensor, encoded_batch], dim=1)
            attn_mask = torch.cat(
                [
                    torch.ones(bos_tokens_tensor.size(), dtype=torch.int64).to(device),
                    attn_mask,
                ],
                dim=1,
            )

        labels = encoded_batch

        with torch.no_grad():
            out_logits = model(encoded_batch, attention_mask=attn_mask).logits

        shift_logits = out_logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        shift_attention_mask_batch = attn_mask[..., 1:].contiguous()

        loss_batch = (
            loss_fct(shift_logits.transpose(1, 2), shift_labels)
            * shift_attention_mask_batch
        ).sum(1)

        # .numpy() doesn't work with bfloat16, so we use float() on tensor directly
        total_loss += float(loss_batch.sum().cpu())

        n_tokens += shift_attention_mask_batch.sum().cpu().numpy()
    return np.exp(total_loss / n_tokens)
