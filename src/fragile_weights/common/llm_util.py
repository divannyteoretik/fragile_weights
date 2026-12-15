from __future__ import annotations

import time
from collections.abc import Iterable
from typing import Any, Mapping

import numpy as np
import torch
from datasets import Dataset, load_dataset
from torch import nn
from torch.utils.data import DataLoader
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    DataCollatorWithPadding,
    PreTrainedTokenizerBase,
)

from fragile_weights.common import util
from fragile_weights.common.dataloader_params import LLMDataloaderParams
from fragile_weights.common.dataset_util import select_samples
from fragile_weights.common.lm_eval_cached import eval_tasks_cached
from fragile_weights.common.util import log

LLM_DATASET_CACHE = {}
LLM_RAW_DATASET_CACHE = {}

LLMBatch = dict[str, torch.Tensor]

DEFAULT_TOKENDIM_MAP = {"gemma3_text": -2}


def transformer_token_dim(model_name: str, activations_ndim: int) -> int:
    """Return the token axis for a supported transformer activation layout."""
    if activations_ndim < 2:
        raise ValueError(f"expected at least 2 dimensions, got {activations_ndim}")
    if activations_ndim == 2:
        return 0
    if activations_ndim in (3, 4):
        return DEFAULT_TOKENDIM_MAP.get(model_name, 1) % activations_ndim
    raise ValueError(f"no default activation layout with {activations_ndim} dimensions")


def transformer_reduction_dims(
    model_name: str, module_name: str, activations: torch.Tensor
) -> tuple[int, ...]:
    """Return batch/token dimensions for a supported transformer layout."""
    if activations.ndim < 2:
        raise ValueError(
            f"expected at least 2 dimensions for {module_name}, "
            f"got shape {tuple(activations.shape)}"
        )
    if activations.ndim == 2:
        return (0,)
    if activations.ndim in (3, 4):
        return (0, transformer_token_dim(model_name, activations.ndim))
    raise ValueError(
        f"no default activation layout for {module_name} with shape "
        f"{tuple(activations.shape)}"
    )


def transformer_dim_reduction(
    model_name: str, module_name: str, activations: torch.Tensor
) -> torch.Tensor:
    """Reduce batch/token axes while retaining activation coordinates.

    Transformer activations generally use `[batch, token, feature]`. Four-
    dimensional q/k activations use `[batch, head, token, feature]` in Gemma
    3 and `[batch, token, head, feature]` in the other supported families.
    """
    reduce_dims = transformer_reduction_dims(model_name, module_name, activations)
    return activations.abs().amax(dim=reduce_dims)


def load_model(config: Mapping[str, Any] | object) -> torch.nn.Module:
    """Load a causal (or multimodal causal) model from CLI-like config."""
    values = util.config_to_dict(config)
    model_name = values["model"]
    model_config = AutoConfig.from_pretrained(model_name)
    if hasattr(model_config, "use_cache"):
        model_config.use_cache = bool(values["use_cache"])

    model_kwargs = {
        "config": model_config,
        "dtype": util.torch_dtype(values["dtype"]),
        "device_map": values["device_map"],
    }
    attn_implementation = values["attn_implementation"]
    if attn_implementation is not None:
        model_kwargs["attn_implementation"] = attn_implementation
    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    except ValueError as error:
        if "Unrecognized configuration class" not in str(error):
            raise
        try:
            from transformers import AutoModelForImageTextToText
        except ImportError:
            raise error from None
        log.warning(
            "AutoModelForCausalLM does not support %s; trying "
            "AutoModelForImageTextToText",
            model_name,
        )
        model = AutoModelForImageTextToText.from_pretrained(model_name, **model_kwargs)

    model.eval()
    return model


def get_llm_input_device(model: nn.Module) -> torch.device:
    """Return the device that consumes an LLM's token inputs."""
    get_embeddings = getattr(model, "get_input_embeddings", None)
    embeddings = get_embeddings() if callable(get_embeddings) else None
    if embeddings is not None:
        return embeddings.weight.device
    return next(model.parameters()).device


def get_llm_dataset(
    dlp: LLMDataloaderParams,
    cache=True,
):
    if cache and dlp in LLM_DATASET_CACHE:
        return LLM_DATASET_CACHE[dlp]

    raw_key = (dlp.path, dlp.name, dlp.column, dlp.split)
    dataset: Dataset
    if cache and raw_key in LLM_RAW_DATASET_CACHE:
        dataset = LLM_RAW_DATASET_CACHE[raw_key]
    else:
        log.info(f"loading dataset: {dlp=}")
        dataset = load_dataset(path=dlp.path, name=dlp.name)[dlp.split]  # ty: ignore[not-subscriptable, invalid-assignment]
        log.info(f"dataset: {dataset}")
        if cache:
            LLM_RAW_DATASET_CACHE[raw_key] = dataset
    row_n_samples = None if dlp.is_single_document else dlp.n_samples
    if not dlp.is_single_document:
        dataset = select_samples(dataset, dlp)
    if row_n_samples is not None and dataset.num_rows < row_n_samples:
        log.warning(
            "requested %d samples but selected only %d",
            row_n_samples,
            dataset.num_rows,
        )

    if cache:
        LLM_DATASET_CACHE[dlp] = dataset

    return dataset


def ensure_pad_token(tokenizer: PreTrainedTokenizerBase) -> None:
    if tokenizer.pad_token is not None:
        return
    if tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
        return
    if tokenizer.unk_token is not None:
        tokenizer.pad_token = tokenizer.unk_token
        return
    raise ValueError("tokenizer has no pad/eos/unk token to use for padding")


def make_llm_padded_dataloader(
    dlp: LLMDataloaderParams,
    tokenizer: PreTrainedTokenizerBase,
    device: torch.device | str | None = None,
) -> DataLoader:
    ensure_pad_token(tokenizer)
    dataset = get_llm_dataset(dlp)

    def tokenize(batch):
        encodings = tokenizer(
            batch[dlp.column],
            add_special_tokens=False,
            truncation=bool(dlp.max_length),
            max_length=dlp.max_length,
        )
        if tokenizer.bos_token_id is not None:
            encodings["input_ids"] = [
                [tokenizer.bos_token_id, *input_ids]
                for input_ids in encodings["input_ids"]
            ]
            encodings["attention_mask"] = [
                [1, *attention_mask] for attention_mask in encodings["attention_mask"]
            ]
        return encodings

    if dlp.is_single_document:
        if dataset.num_rows != 1:
            raise ValueError(
                f"expected one document, but dataset has {dataset.num_rows} rows"
            )
        if dlp.max_length <= 0:
            raise ValueError("max_length must be positive for a single document")
        token_ids = tokenizer(dataset[0][dlp.column], add_special_tokens=False)[
            "input_ids"
        ]
        chunk_offset = max(0, dlp.offset or 0)
        start = chunk_offset * dlp.max_length
        available = max(0, len(token_ids) - start) // dlp.max_length
        n_samples = dlp.n_samples if dlp.n_samples is not None else available
        if n_samples < 0 or n_samples > available:
            raise ValueError(
                f"requested {n_samples} chunks but only {available} are available"
            )
        end = start + n_samples * dlp.max_length
        samples: list[dict[str, list[int]]] = []
        for i in range(start, end, dlp.max_length):
            input_ids = token_ids[i : i + dlp.max_length]
            if tokenizer.bos_token_id is not None:
                input_ids = [tokenizer.bos_token_id, *input_ids]
            samples.append(
                {"input_ids": input_ids, "attention_mask": [1] * len(input_ids)}
            )
        ds = samples
    else:
        ds = dataset.map(tokenize, batched=True, remove_columns=dataset.column_names)
    collator = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt")

    def collate(samples):
        batch = collator(samples)
        return (
            batch
            if device is None
            else {name: value.to(device) for name, value in batch.items()}
        )

    return DataLoader(ds, batch_size=dlp.batch_size, collate_fn=collate)  # ty: ignore[invalid-argument-type]


def make_llama_perplexity_batches(
    batches: Iterable[LLMBatch],
    tokenizer: PreTrainedTokenizerBase,
    *,
    scored_length: int,
) -> list[LLMBatch]:
    """Rewindow selected tokens using llama-perplexity's default protocol.

    The existing evaluation samples define the data selection. Their per-sample
    BOS tokens and padding are removed, the selected tokens are concatenated,
    one initial BOS is restored, and non-overlapping 2*scored_length windows
    score only their latter half.
    """
    if scored_length < 1:
        raise ValueError("scored_length must be positive")

    token_ids: list[int] = []
    device: torch.device | None = None
    bos_token_id = tokenizer.bos_token_id
    for batch in batches:
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"].bool()
        device = input_ids.device
        for row_ids, row_mask in zip(input_ids, attention_mask, strict=True):
            values = row_ids[row_mask].tolist()
            if bos_token_id is not None and values and values[0] == bos_token_id:
                values = values[1:]
            token_ids.extend(int(value) for value in values)

    if bos_token_id is not None:
        token_ids.insert(0, bos_token_id)
    context_length = 2 * scored_length
    n_windows = len(token_ids) // context_length
    if n_windows < 1 or device is None:
        raise ValueError(
            f"llama-style perplexity requires at least {context_length} selected "
            f"tokens, found {len(token_ids)}"
        )

    result: list[LLMBatch] = []
    for window_number in range(n_windows):
        start = window_number * context_length
        window = torch.tensor(
            token_ids[start : start + context_length],
            dtype=torch.long,
            device=device,
        ).unsqueeze(0)
        attention_mask = torch.ones_like(window)
        loss_mask = torch.zeros_like(window, dtype=torch.bool)
        loss_mask[..., scored_length:] = True
        result.append(
            {
                "input_ids": window,
                "attention_mask": attention_mask,
                "loss_mask": loss_mask,
            }
        )
    return result


def llm_loss_and_tokens(
    model: nn.Module, input_data: dict[str, torch.Tensor]
) -> tuple[torch.Tensor, int]:
    model_inputs = {
        name: value for name, value in input_data.items() if name != "loss_mask"
    }
    output = model(**model_inputs)
    logits = output.logits[..., :-1, :].contiguous()
    labels = input_data["input_ids"][..., 1:].contiguous()
    valid = input_data["attention_mask"][..., 1:].bool().contiguous()
    loss_mask = input_data.get("loss_mask")
    if loss_mask is not None:
        valid &= loss_mask[..., 1:].bool()
    flat_valid = valid.reshape(-1)
    valid_logits = logits.reshape(-1, logits.shape[-1])[flat_valid]
    loss = nn.functional.cross_entropy(
        valid_logits,
        labels.reshape(-1)[flat_valid],
        reduction="sum",
    )
    return loss, int(flat_valid.sum())


def llm_loss(model: nn.Module, input_data: dict[str, torch.Tensor]) -> torch.Tensor:
    return llm_loss_and_tokens(model, input_data)[0]


def perplexity(
    model: nn.Module,
    batches: Iterable[LLMBatch],
    *,
    protocol: str = "ppl",
):
    with torch.inference_mode():
        total_loss = np.float64(0.0)
        total_tokens = np.int64(0)

        for batch_index, batch in enumerate(batches):
            loss, n_tokens = llm_loss_and_tokens(model, batch)
            loss_value = float(loss)
            # batch_nll = loss_value / n_tokens
            # log.info(
            #     "PPL_DEBUG protocol=%s batch=%d tokens=%d nll=%.6f ppl=%.6g",
            #     protocol,
            #     batch_index,
            #     n_tokens,
            #     batch_nll,
            #     np.exp(batch_nll),
            # )
            total_loss += loss_value
            total_tokens += n_tokens

        aggregate_nll = total_loss / total_tokens
        # log.info(
        #     "PPL_DEBUG protocol=%s aggregate tokens=%d nll=%.6f ppl=%.6g",
        #     protocol,
        #     total_tokens,
        #     aggregate_nll,
        #     np.exp(aggregate_nll),
        # )
        return np.exp(aggregate_nll)


def compute_perplexity(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    dlp: LLMDataloaderParams,
    cache=True,
):
    batches = make_llm_padded_dataloader(
        dlp,
        tokenizer,
        device=get_llm_input_device(model),
    )
    return perplexity(model, batches)


def compute_llama_perplexity(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    dlp: LLMDataloaderParams,
):
    batches = make_llm_padded_dataloader(
        dlp,
        tokenizer,
        device=get_llm_input_device(model),
    )
    llama_batches = make_llama_perplexity_batches(
        batches,
        tokenizer,
        scored_length=dlp.max_length,
    )
    return perplexity(model, llama_batches, protocol="ppl_llama")


def eval_ppl_and_acc(
    model,
    tokenizer,
    n_samples,
    acc_tasks: list[str] | tuple[str, ...] | None,
    ppl_tasks: list[LLMDataloaderParams],
    ppl_metrics: tuple[str, ...] = ("ppl", "ppl_llama"),
):
    log.info("performing evaluation")
    start_time = time.time()
    unsupported_metrics = set(ppl_metrics) - {"ppl", "ppl_llama"}
    if unsupported_metrics:
        raise ValueError(
            f"unsupported perplexity metrics: {sorted(unsupported_metrics)}"
        )
    ppl_results = {}
    ppl_llama_results = {}
    for task in ppl_tasks:
        if "ppl" in ppl_metrics:
            ppl_results[task.path] = compute_perplexity(model, tokenizer, dlp=task)
        if "ppl_llama" in ppl_metrics:
            ppl_llama_results[task.path] = compute_llama_perplexity(
                model, tokenizer, dlp=task
            )

    log.info(f"============= ppl_results: {ppl_results}")
    log.info(f"============= ppl_llama_results: {ppl_llama_results}")
    mean_ppl = sum(ppl_results.values()) / len(ppl_results) if ppl_results else None
    log.info(f"============= mean_ppl: {mean_ppl}")

    mean_acc = None
    acc_results = {}
    acc_results_short = {}
    if acc_tasks:
        acc_results = eval_tasks_cached(model, acc_tasks, limit=n_samples)
        acc_results_short = {
            t: acc_results["results"][t]["acc,none"] for t in acc_tasks
        }
        mean_acc = sum(acc_results_short.values()) / len(acc_results_short)
    res_short = {
        "ppl": mean_ppl,
        "ppl_llama": (
            sum(ppl_llama_results.values()) / len(ppl_llama_results)
            if ppl_llama_results
            else None
        ),
        "acc": acc_results_short,
    }
    log.info(f"============= mean_acc: {mean_acc}")
    end_time = time.time()
    log.info(f"============= eval time: {end_time - start_time} seconds")
    log.info(f"============= eval results summary: {res_short}")

    res = {"acc": acc_results}
    if "ppl" in ppl_metrics:
        res["ppl"] = ppl_results
    if "ppl_llama" in ppl_metrics:
        res["ppl_llama"] = ppl_llama_results
    return res
